#pragma once

#include "common.h"
#include <cerrno>
#include <csignal>
#include <filesystem>
#include <functional>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace paraketto {

static inline void mkdirs(const std::string& path) {
    if (path.empty()) return;
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) throw Error("Cannot create model directory " + path + ": " + error.message());
}

static inline void ensure_file(const std::string& path, const char* url,
                               const std::function<void(const std::string&)>& verify = {}) {
    if (access(path.c_str(), F_OK) == 0) return;
    auto directory = std::filesystem::path(path).parent_path();
    if (directory.empty()) directory = ".";
    mkdirs(directory.string());

    // Serialize cache misses, including recovery of the named staging file on
    // filesystems without anonymous temporary files. Cache hits need no lock.
    struct Descriptor {
        int fd;
        ~Descriptor() { if (fd >= 0) close(fd); }
    } lock{open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)};
    if (lock.fd < 0) throw Error("Cannot open model directory " + directory.string());
    while (flock(lock.fd, LOCK_EX) != 0) {
        if (errno != EINTR) throw Error("Cannot lock model directory " + directory.string());
    }
    if (access(path.c_str(), F_OK) == 0) return;

    // The creation mode respects the caller's umask and default directory ACL.
    Descriptor output{open(directory.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0644)};
    struct StagingFile {
        std::string name;
        ~StagingFile() { if (!name.empty()) unlink(name.c_str()); }
    } staging;
    if (output.fd < 0) {
        const auto part = path + ".part";
        if (unlink(part.c_str()) != 0 && errno != ENOENT)
            throw Error("Cannot remove interrupted download " + part);
        output.fd = open(part.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
        if (output.fd < 0) throw Error("Cannot create download beside " + path);
        staging.name = part;
    }

    fprintf(stderr, "Downloading %s\n", path.c_str());
    const pid_t parent = getpid();
    const pid_t pid = fork();
    if (pid < 0) throw Error("Cannot start curl to download " + path);
    if (pid == 0) {
        // Stop the transfer if the requesting process dies, including between
        // fork and prctl. Curl writes only to the already-open staging inode.
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) < 0 || getppid() != parent ||
            dup2(output.fd, STDOUT_FILENO) < 0 || fcntl(STDOUT_FILENO, F_SETFD, 0) < 0) _exit(127);
        execlp("curl", "curl", "-#", "-fL", "--output", "-", url, nullptr);
        _exit(127);
    }
    int status;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw Error(std::string("Download failed: ") + url);

    const auto fd_path = "/proc/self/fd/" + std::to_string(output.fd);
    if (verify) verify(fd_path);
    if (staging.name.empty()) {
        if (linkat(AT_FDCWD, fd_path.c_str(), AT_FDCWD, path.c_str(), AT_SYMLINK_FOLLOW) != 0 &&
            errno != EEXIST) throw Error("Cannot install downloaded weights at " + path);
    } else if (rename(staging.name.c_str(), path.c_str()) != 0) {
        throw Error("Cannot install downloaded weights at " + path);
    }
}

} // namespace paraketto

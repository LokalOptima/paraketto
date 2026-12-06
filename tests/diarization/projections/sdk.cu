// Adapt to the pinned v0.3.1 ggml CUDA ABI. The first SDK call in a given
// layer/shape captures its *real* input and hashes the tuned CUDA output.
// Controlled replay uses the same exported kernel entry points and stream.
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Plain = void (*)(ggml_backend_cuda_context&, const ggml_tensor*, const ggml_tensor*, ggml_tensor*);
using Biased = void (*)(ggml_backend_cuda_context&, const ggml_tensor*, const ggml_tensor*, const ggml_tensor*, ggml_tensor*);
static constexpr char plain_name[] = "_Z27ggml_cuda_mul_mat_skinny_q8R25ggml_backend_cuda_contextPK11ggml_tensorS3_PS1_";
static constexpr char biased_name[] = "_Z32ggml_cuda_mul_mat_skinny_q8_biasR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_";
static void* tuned() {
    static void* module = [] {
        const char* path = std::getenv("PROJECTION_Q8_MODULE");
        if (!path) throw std::runtime_error("PROJECTION_Q8_MODULE is required");
        auto* m = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!m) throw std::runtime_error(dlerror());
        return m;
    }();
    return module;
}
static Plain plain() {
    static auto fn = reinterpret_cast<Plain>(dlsym(tuned(), plain_name));
    if (!fn) throw std::runtime_error("missing SDK Q8 projection");
    return fn;
}
static Biased biased() {
    static auto fn = reinterpret_cast<Biased>(dlsym(tuned(), biased_name));
    if (!fn) throw std::runtime_error("missing SDK Q8 bias projection");
    return fn;
}

extern "C" uint64_t projection_hash(const float* data, size_t count) {
    // Diagnostic fingerprint of float bits, independent of signed-zero handling.
    uint64_t hash = UINT64_C(14695981039346656037);
    const auto* bytes = reinterpret_cast<const unsigned char*>(data);
    for (size_t i = 0; i < count * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}
static void capture(ggml_backend_cuda_context& ctx, const ggml_tensor* w,
                    const ggml_tensor* x, const ggml_tensor* b, const ggml_tensor* y) {
    const char* dir = std::getenv("PROJECTION_CAPTURE_DIR");
    if (!dir || (x->ne[1] != 265 && x->ne[1] != 530) ||
        std::string(w->name).find("encoder.layers.") != 0) return;
    static std::set<std::string> seen;
    const auto name = std::string(w->name) + "." + std::to_string(x->ne[1]);
    if (!seen.insert(name).second) return;
    if (x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(y))
        throw std::runtime_error("unexpected SDK capture layout for " + name);
    std::vector<float> input(ggml_nelements(x)), output(ggml_nelements(y));
    auto stream = ctx.stream();
    CUDA_CHECK(cudaMemcpyAsync(input.data(), x->data, ggml_nbytes(x), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(output.data(), y->data, ggml_nbytes(y), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const uint64_t meta[] = {uint64_t(x->ne[0]), uint64_t(x->ne[1]), uint64_t(y->ne[0]),
                             uint64_t(b != nullptr), projection_hash(output.data(), output.size())};
    std::ofstream file(std::filesystem::path(dir)/name, std::ios::binary);
    file.write(reinterpret_cast<const char*>(meta),sizeof(meta));
    file.write(reinterpret_cast<const char*>(input.data()),input.size()*sizeof(float));
    if (!file) throw std::runtime_error("cannot save SDK activation " + name);
}
// SDK symbol interposition is used only while recording the activation fixtures.
void ggml_cuda_mul_mat_skinny_q8(ggml_backend_cuda_context& c, const ggml_tensor* w,
                                const ggml_tensor* x, ggml_tensor* y) {
    plain()(c,w,x,y);
    capture(c,w,x,nullptr,y);
}
void ggml_cuda_mul_mat_skinny_q8_bias(ggml_backend_cuda_context& c, const ggml_tensor* w,
                                     const ggml_tensor* x, const ggml_tensor* b, ggml_tensor* y) {
    biased()(c,w,x,b,y);
    capture(c,w,x,b,y);
}
extern "C" cudaStream_t projection_stream(ggml_backend_t backend) {
    return static_cast<ggml_backend_cuda_context*>(backend->context)->stream();
}
extern "C" void projection_q8(ggml_backend_t backend, const ggml_tensor* w,
                              const ggml_tensor* x, const ggml_tensor* b, ggml_tensor* y) {
    auto& ctx = *static_cast<ggml_backend_cuda_context*>(backend->context);
    if (b) biased()(ctx,w,x,b,y); else plain()(ctx,w,x,y);
}

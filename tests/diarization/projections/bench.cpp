#include "paraketto.h"
#include "gemm.h"
#include <ggml.h>
#include <gguf.h>
#include <ggml-cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
extern "C" cudaStream_t projection_stream(ggml_backend_t);
extern "C" void projection_q8(ggml_backend_t,const ggml_tensor*,const ggml_tensor*,const ggml_tensor*,ggml_tensor*);
extern "C" uint64_t projection_hash(const float*,size_t);
extern "C" void projection_expand(const void*,half*,int,cudaStream_t);
extern "C" void projection_input(const float*,half*,int,cudaStream_t);
extern "C" void projection_output(const half*,const float*,float*,int,int,cudaStream_t);
extern "C" void projection_wide(const half*,const half*,half*,int,int,int,cudaStream_t);

static constexpr const char* names[] = {"attn.w_qkv","attn.out_proj","ffn.net.0","ffn.net.3","all"};
static constexpr const char* methods[] = {"tuned_q8","cutlass_acc16","cutlass_acc32"};
static constexpr int input_width[] = {512,512,512,2048};
static constexpr int output_width[] = {1536,512,2048,512};
static constexpr int replays[] = {32,64,24,24,8};

struct Event {
    cudaEvent_t e{};
    Event() { CUDA_CHECK(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
    void record(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(e,s)); }
    void wait() { CUDA_CHECK(cudaEventSynchronize(e)); }
    float since(const Event& begin) const {
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,begin.e,e)); return ms;
    }
};

struct Memory {
    std::vector<void*> owned;
    template<class T> T* allocate(size_t count) {
        T* p=nullptr; CUDA_CHECK(cudaMalloc(&p,count*sizeof(T))); owned.push_back(p); return p;
    }
    ~Memory() { for (auto p:owned) cudaFree(p); }
};

struct Matrix {
    ggml_tensor* w;
    ggml_tensor* bias;
    half* half_w;
};
struct Call {
    int type, rows, layer;
    Matrix* matrix;
    ggml_tensor* x;
    ggml_tensor* y;
    uint64_t hash;
    uint64_t method_hash[3]{};
};
struct Runner {
    ggml_backend_t backend;
    cudaStream_t stream;
    half *xh, *yh;
    void run(const Call& call,int method) const {
        const auto& m=*call.matrix;
        if (method==0) {
            projection_q8(backend,m.w,call.x,m.bias,call.y);
        } else {
            const int k=input_width[call.type], n=output_width[call.type];
            projection_input(static_cast<const float*>(call.x->data),xh,call.rows*k,stream);
            if (method==1) paraketto::gemm_nt(stream,xh,call.rows,k,m.half_w,n,yh);
            else projection_wide(xh,m.half_w,yh,call.rows,k,n,stream);
            projection_output(yh,m.bias?static_cast<const float*>(m.bias->data):nullptr,
                              static_cast<float*>(call.y->data),n,call.rows*n,stream);
        }
    }
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    Graph(const Runner& run, const std::vector<Call>& calls, int group, int method) {
        CUDA_CHECK(cudaStreamBeginCapture(run.stream,cudaStreamCaptureModeThreadLocal));
        for (const Call& c:calls) if (group==4 || group==c.type) run.run(c,method);
        CUDA_CHECK(cudaStreamEndCapture(run.stream,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable,graph,0));
        CUDA_CHECK(cudaGraphUpload(executable,run.stream));
        CUDA_CHECK(cudaStreamSynchronize(run.stream));
    }
    ~Graph() { cudaGraphExecDestroy(executable); cudaGraphDestroy(graph); }
};
struct Asr {
    paraketto::Pipeline pipe;
    cudaStream_t regular{},priority{};
    int frames=0, encoded=0;
    std::vector<half> reference;
    Asr(const char* audio, const char* weights) {
        pipe.init(paraketto::Weights::prefetch(weights)); regular=pipe.stream;
        int least,highest; CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least,&highest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&priority,cudaStreamNonBlocking,highest));
        pipe.cuda_model.stream=priority;
        auto wav=paraketto::read_wav(audio);
        if (wav.samples.size()<1600000) throw std::runtime_error("need 100 seconds for the encoder load");
        int total=0; pipe.mel.compute(wav.samples.data(),1600000,pipe.cuda_model.mel_fp32,total,frames,priority);
        encoded=pipe.cuda_model.encode_gpu(frames);
        CUDA_CHECK(cudaStreamSynchronize(priority));
        reference=snapshot();
    }
    ~Asr() { pipe.cuda_model.stream=regular; cudaStreamDestroy(priority); }
    std::vector<half> snapshot() {
        std::vector<half> out(size_t(encoded)*paraketto::D_JOINT);
        CUDA_CHECK(cudaMemcpy(out.data(),pipe.cuda_model.enc_proj_all,out.size()*sizeof(half),cudaMemcpyDeviceToHost));
        return out;
    }
    void check() {
        auto actual=snapshot();
        if (std::memcmp(actual.data(),reference.data(),actual.size()*sizeof(half)))
            throw std::runtime_error("concurrent ASR encoder output changed");
    }
};
static std::vector<float> output(const Call& c) {
    std::vector<float> values(ggml_nelements(c.y));
    CUDA_CHECK(cudaMemcpy(values.data(),c.y->data,ggml_nbytes(c.y),cudaMemcpyDeviceToHost));
    return values;
}
static void validate(Runner& r,std::vector<Call>& calls,std::ostream& out) {
    for (Call& c:calls) {
        std::vector<float> reference;
        for(int m=0;m<3;++m) {
            r.run(c,m); CUDA_CHECK(cudaStreamSynchronize(r.stream));
            auto y=output(c);
            const auto hash=projection_hash(y.data(),y.size());
            c.method_hash[m]=hash;
            if(m==0) {
                if(hash!=c.hash) throw std::runtime_error("Q8 replay differs from captured SDK: "+std::string(c.matrix->w->name));
                reference=std::move(y); continue;
            }
            double delta2=0,ref2=0,peak=0;
            for (size_t i=0;i<y.size();++i) {
                if (!std::isfinite(y[i]) || !std::isfinite(reference[i])) throw std::runtime_error("nonfinite projection");
                double d=double(y[i])-reference[i]; delta2+=d*d;
                ref2+=double(reference[i])*reference[i]; peak=std::max(peak,std::abs(d));
            }
            out<<c.rows<<','<<c.layer<<','<<names[c.type]<<','<<methods[m]<<','<<y.size()<<','
               <<delta2<<','<<ref2<<','<<peak<<'\n';
        }
    }
}
static void trial(const Runner& runner,Asr& asr,const Graph* graph,int repeats,bool concurrent,
                  const char* mode,int rows,int group,int method,int rep,std::ostream& csv) {
    Event anchor, p0, p1, a0, a1;
    anchor.record(runner.stream); anchor.wait();
    std::promise<void> go,ready; auto start=go.get_future();
    auto worker=std::async(std::launch::async,[&]() {
        ready.set_value(); start.wait();
        if (graph) {
            p0.record(runner.stream);
            for (int i=0;i<repeats;++i) CUDA_CHECK(cudaGraphLaunch(graph->executable,runner.stream));
            p1.record(runner.stream); p1.wait();
        }
    });
    ready.get_future().wait();
    auto begin=Clock::now();go.set_value();
    if(concurrent) {
        a0.record(asr.priority); asr.pipe.cuda_model.encode_gpu(asr.frames);
        a1.record(asr.priority); a1.wait();
    }
    worker.get();
    double wall=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    double starts_p=graph?p0.since(anchor):0, ends_p=graph?p1.since(anchor):0;
    double starts_a=concurrent?a0.since(anchor):0,ends_a=concurrent?a1.since(anchor):0;
    double overlap=std::max(0.0,std::min(ends_p,ends_a)-std::max(starts_p,starts_a));
    if(concurrent) asr.check();
    csv<<mode<<','<<rep<<','<<rows<<','<<names[group]<<','<<methods[method]<<','<<repeats<<','
       <<wall<<','<<ends_p-starts_p<<','<<ends_a-starts_a<<','<<overlap<<'\n';
}
int main(int argc,char** argv) try {
    if(argc!=7) {
        std::cerr<<"Usage: bench MODEL_Q8 ASR_WEIGHTS PCM CAPTURE_DIR OUTPUT_PREFIX forward|reverse\n";
        return 2;
    }
    const bool reverse=std::string(argv[6])=="reverse";
    if(!reverse && std::string(argv[6])!="forward") return 2;
    Asr asr(argv[3],argv[2]);
    ggml_backend_t backend=ggml_backend_cuda_init(0);
    if(!backend) throw std::runtime_error("SDK CUDA backend init failed");
    Memory mem;
    cudaStream_t stream=projection_stream(backend);
    Runner runner{backend,stream,mem.allocate<half>(530*2048),mem.allocate<half>(530*2048)};
    ggml_context* weight_meta{};
    auto* uf=gguf_init_from_file(argv[1],{true,&weight_meta});
    auto* fixtures=ggml_init({8ul<<20,nullptr,true});
    if (!uf || !weight_meta || !fixtures) throw std::runtime_error("GGUF or GGML metadata unavailable");
    std::ifstream weights(argv[1],std::ios::binary);
    auto load_tensor=[&](const std::string& name,ggml_type type) {
        auto* t=ggml_get_tensor(weight_meta,name.c_str());
        if (!t || t->type!=type) throw std::runtime_error("missing tensor "+name);
        const auto id=gguf_find_tensor(uf,name.c_str()); auto bytes=ggml_nbytes(t);
        std::vector<char> host(bytes);
        weights.seekg(gguf_get_data_offset(uf)+gguf_get_tensor_offset(uf,id));
        if(!weights.read(host.data(),bytes)) throw std::runtime_error("truncated weight "+name);
        t->data=mem.allocate<char>(bytes);
        CUDA_CHECK(cudaMemcpy(t->data,host.data(),bytes,cudaMemcpyHostToDevice)); return t;
    };
    Matrix matrices[31][4]{};
    size_t qbytes=0,hbytes=0;
    for(int layer=0;layer<31;++layer) for(int type=0;type<4;++type) {
        auto& m=matrices[layer][type];
        auto name="encoder.layers."+std::to_string(layer)+"."+names[type];
        m.w=load_tensor(name+".weight",GGML_TYPE_Q8_0);
        if(m.w->ne[0]!=input_width[type] || m.w->ne[1]!=output_width[type])
            throw std::runtime_error("unexpected projection shape");
        if(type!=0) m.bias=load_tensor(name+".bias",GGML_TYPE_F32);
        m.half_w=mem.allocate<half>(ggml_nelements(m.w));
        qbytes+=ggml_nbytes(m.w);hbytes+=2*ggml_nelements(m.w);
    }
    Event start,end;start.record(stream);
    for(auto& layer:matrices) for(auto& m:layer)
        projection_expand(m.w->data,m.half_w,ggml_nelements(m.w),stream);
    end.record(stream);end.wait();
    std::cerr<<"FP16 conversion "<<end.since(start)<<" ms, Q8 matrix bytes "<<qbytes
             <<", FP16 bytes "<<hbytes<<", replacement delta "<<hbytes-qbytes<<"\n";
    std::string prefix=argv[5];
    std::ofstream timing(prefix+".csv"),errors(prefix+".errors.csv");
    timing.exceptions(std::ios::badbit|std::ios::failbit);
    errors.exceptions(std::ios::badbit|std::ios::failbit);
    timing<<"mode,repeat,rows,projection,method,window_replays,wall_ms,projection_ms,encoder_ms,overlap_ms\n";
    errors<<"rows,layer,projection,method,values,delta_sum_squares,reference_sum_squares,max_absolute\n"<<std::setprecision(16);
    for(int rows:std::array<int,2>{reverse?530:265,reverse?265:530}) {
        Memory io; std::vector<Call> calls;
        for(int layer=0;layer<31;++layer) for(int type=0;type<4;++type) {
            auto& m=matrices[layer][type];
            auto path=Path(argv[4])/(std::string(m.w->name)+"."+std::to_string(rows));
            std::ifstream file(path,std::ios::binary); uint64_t header[5]{};
            if (!file.read(reinterpret_cast<char*>(header),sizeof(header)) || header[0]!=uint64_t(input_width[type])
                || header[1]!=uint64_t(rows) || header[2]!=uint64_t(output_width[type])
                || header[3]!=uint64_t(m.bias!=nullptr)) throw std::runtime_error("invalid SDK fixture "+path.string());
            auto* x=ggml_new_tensor_2d(fixtures,GGML_TYPE_F32,input_width[type],rows);
            auto* y=ggml_new_tensor_2d(fixtures,GGML_TYPE_F32,output_width[type],rows);
            x->data=io.allocate<float>(ggml_nelements(x));y->data=io.allocate<float>(ggml_nelements(y));
            std::vector<float> input(ggml_nelements(x));
            if(!file.read(reinterpret_cast<char*>(input.data()),ggml_nbytes(x)))
                throw std::runtime_error("truncated SDK fixture "+path.string());
            CUDA_CHECK(cudaMemcpy(x->data,input.data(),ggml_nbytes(x),cudaMemcpyHostToDevice));
            calls.push_back({type,rows,layer,&m,x,y,header[4]});
        }
        validate(runner,calls,errors);
        std::cerr<<"Verified all 124 projections against SDK at "<<rows<<" rows\n";
        for(int group=0;group<5;++group) {
            std::array<std::unique_ptr<Graph>,3> gs;
            for(int m=0;m<3;++m) gs[m]=std::make_unique<Graph>(runner,calls,group,m);
            for(int rep=0;rep<4;++rep) {
                trial(runner,asr,nullptr,0,true,"encoder",rows,group,0,rep,timing);
                for(int j=0;j<3;++j) {
                    int m=(rep+(reverse?2-j:j))%3;
                    for(int k=0;k<2;++k) {
                        bool shared=(k+rep+int(reverse))%2;
                        trial(runner,asr,gs[m].get(),replays[group],shared,shared?"shared":"solo",
                              rows,group,m,rep,timing);
                    }
                }
            }
            // Verify every output with the real ASR encoder outstanding.
            for(int m=0;m<3;++m) {
                trial(runner,asr,gs[m].get(),1,true,"verify",rows,group,m,0,timing);
                for(const auto& c:calls) if (group==4 || group==c.type) {
                    auto y=output(c);
                    if(projection_hash(y.data(),y.size())!=c.method_hash[m])
                        throw std::runtime_error("concurrent projection changed at "+std::string(c.matrix->w->name));
                }
            }
            timing.flush();
        }
    }
    ggml_free(fixtures);ggml_free(weight_meta);gguf_free(uf);ggml_backend_free(backend);
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}

#include "sortformer_window.h"
#include "sortformer_gguf.h"
#include "fp16_projection.h"
#include "speaker_cache.h"
#include "common.h"

#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace paraketto::diarization {
namespace {

#include "q8_tensorcore.cuh"

constexpr int channels = 512, heads = 8, head_dim = 64, hidden = 192;

template<class T> struct DeviceBuffer {
    T* data = nullptr;
    size_t capacity = 0;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); }

    void reserve(size_t count) {
        if (count <= capacity) return;
        T* next = nullptr;
        CUDA_CHECK(cudaMalloc(&next, sizeof(T)*count));
        if (data) cudaFree(data);
        data = next;
        capacity = count;
    }
    void load(const void* ptr, size_t count) {
        reserve(count);
        CUDA_CHECK(cudaMemcpy(data, ptr, count*sizeof(T), cudaMemcpyHostToDevice));
    }
};

struct Linear {
    int in = 0, out = 0;
    DeviceBuffer<int8_t> weights;
    DeviceBuffer<half> scales;
    DeviceBuffer<float> bias;
    DeviceBuffer<half> expanded;
    void load(const SortformerGguf& file, const std::string& base, int input, int output, bool biased,
              DeviceBuffer<uint8_t>* staging = nullptr) {
        in = input;
        out = output;
        const auto* blocks = file.tensor(base+".weight", 8, {uint64_t(in),uint64_t(out)});
        const size_t count = size_t(in)*out/32;
        if (biased) bias.load(file.tensor(base+".bias", 0, {uint64_t(out)}), out);
        if (staging) {
            staging->load(blocks, count*34);
            expanded.reserve(count*32);
            expand_q8_projection(staging->data, expanded.data, input*output, nullptr);
            CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        std::vector<int8_t> values(count*32);
        std::vector<uint16_t> factors(count);
        for (size_t block = 0; block < count; ++block) {
            std::memcpy(&factors[block], blocks + block*34, 2);
            std::memcpy(&values[block*32], blocks + block*34 + 2, 32);
        }
        weights.load(values.data(), values.size());
        scales.load(factors.data(), factors.size());
    }
};

struct Norm {
    DeviceBuffer<float> scale, shift;
    void load(const SortformerGguf& file, const std::string& base) {
        scale.load(file.tensor(base+".weight", 0, {channels}), channels);
        shift.load(file.tensor(base+".bias", 0, {channels}), channels);
    }
};

struct Block {
    Norm attention_norm, ff_norm;
    Linear qkv, attention_out, ff_in, ff_out;
};

struct Workspace {
    DeviceBuffer<float> residual, norm, qkv, ff, attention, projected;
    DeviceBuffer<int8_t> quantized;
    DeviceBuffer<float> scales, flash;
    DeviceBuffer<float2> exponents;
    DeviceBuffer<half> q, k, v;
    DeviceBuffer<half> linear_input, linear_output;
    void reserve(int tokens, bool fp16, int resident_blocks) {
        const int q8_padded = (tokens + 63) / 64 * 64;
        residual.reserve(size_t(tokens)*channels);
        norm.reserve(size_t(tokens)*channels);
        qkv.reserve(size_t(tokens)*3*channels);
        ff.reserve(size_t(tokens)*2048);
        attention.reserve(size_t(tokens)*channels);
        // The stack (1024 to 512) and speaker projection (512 to 192) always use Q8.
        const size_t q8_input = fp16 ? 1024 : 2048;
        if (fp16) {
            linear_input.reserve(size_t(tokens)*2048);
            linear_output.reserve(size_t(tokens)*2048);
        }
        projected.reserve(size_t(tokens)*192);
        quantized.reserve(size_t(q8_padded)*q8_input);
        scales.reserve(size_t(q8_padded)*q8_input/32);
        q.reserve(size_t(q8_padded) * channels);
        k.reserve(size_t(q8_padded) * channels);
        v.reserve(size_t(q8_padded) * channels);
        // This bound grows monotonically with the reservation. Smaller shapes
        // can use more partitions per output tile during graph capture.
        const size_t partial_rows = size_t(resident_blocks + 2 * (q8_padded / 64) * heads) * 64;
        flash.reserve(partial_rows * head_dim);
        exponents.reserve(partial_rows);
    }
};

int blocks(size_t size) { return int((size+255)/256); }

void linear(const Linear& weight, const float* input, float* output, int rows,
            Workspace& scratch, cudaStream_t stream) {
    if (weight.expanded.data) {
        fp16_projection(input, weight.expanded.data, weight.bias.data, output, rows, weight.in, weight.out,
                        scratch.linear_input.data, scratch.linear_output.data, stream);
        return;
    }
    const int active_rows = (rows + 7) / 8 * 8;
    const int q8_blocks = weight.in / 32;
    const int grid_size = blocks(size_t(active_rows) * weight.in / 4);
    auto* quantized = reinterpret_cast<char4*>(scratch.quantized.data);
    if (reinterpret_cast<uintptr_t>(input) % alignof(float4) == 0) {
        skq8_quantize_four<true><<<grid_size, 256, 0, stream>>>(
            input, quantized, scratch.scales.data, q8_blocks, rows);
    } else {
        skq8_quantize_four<false><<<grid_size, 256, 0, stream>>>(
            input, quantized, scratch.scales.data, q8_blocks, rows);
    }
    int logical_splits = 1;
    while (logical_splits < 4 && weight.out / 32 * logical_splits < 128 &&
           weight.in % (SKQ8_KSTEP * logical_splits * 2) == 0)
        logical_splits *= 2;
    const dim3 grid(weight.out / 32, 1, (rows + SKQ8_NPAD - 1) / SKQ8_NPAD);
    skq8_gemm_local<<<grid, SKQ8_WARPS * 32, SKQ8_STAGES * SKQ8_STAGE_BYTES, stream>>>(
        weight.weights.data, weight.scales.data, scratch.quantized.data, scratch.scales.data,
        weight.bias.data, output, weight.out, rows, weight.in, active_rows, logical_splits);
}

__global__ void norm_kernel(const float* x, const float* scale, const float* shift, float* out) {
    const int base = blockIdx.x * channels;
    float sum = 0, sq = 0;
    for (int c=threadIdx.x;c<channels;c+=blockDim.x) {
        const float value=x[base+c];
        sum += value;
        sq += value*value;
    }
    for (int d=16;d;d/=2) {
        sum += __shfl_xor_sync(0xffffffff,sum,d);
        sq += __shfl_xor_sync(0xffffffff,sq,d);
    }
    const float mean = sum / channels;
    const float stdinv = rsqrtf(sq / channels - mean * mean + 1e-5f);
    for (int c=threadIdx.x;c<channels;c+=blockDim.x)
        out[base+c] = (x[base+c]-mean)*stdinv*scale[c]+shift[c];
}

void normalize(const Norm& weights, const float* x, float* y, int rows, cudaStream_t stream) {
    norm_kernel<<<rows,32,0,stream>>>(x,weights.scale.data,weights.shift.data,y);
}

__global__ void residual_add(float* x, const float* delta, int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<count) x[i]+=delta[i];
}
__global__ void erf_gelu(float* x, int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<count) x[i]=0.5f*x[i]*(1.0f+erff(x[i]*0.7071067811865475f));
}
__global__ void rope_qkv(const float* qkv, half* query, half* key, half* value, int rows, int padded, float frequency_base) {
    const int pair = threadIdx.x;
    const int h = blockIdx.y, t = blockIdx.x;
    const int out = (h*padded+t)*head_dim+pair;
    if (t >= rows) {
        query[out]=query[out+32]=key[out]=key[out+32]=value[out]=value[out+32]=__float2half(0);
        return;
    }
    const int in = (t*3)*channels+h*head_dim+pair;
    const float angle = t*__powf(frequency_base,float(pair));
    float sn,cs;
    sn=__sinf(angle);
    cs=__cosf(angle);
    float qa=qkv[in],qb=qkv[in+32],ka=qkv[in+channels],kb=qkv[in+channels+32];
    query[out]=__hmul(__float2half(0.125f), __float2half(qa*cs-qb*sn));
    query[out+32]=__hmul(__float2half(0.125f), __float2half(qa*sn+qb*cs));
    key[out]=__float2half(ka*cs-kb*sn);
    key[out+32]=__float2half(ka*sn+kb*cs);
    value[out]=__float2half(qkv[in+channels*2]);
    value[out+32]=__float2half(qkv[in+channels*2+32]);
}

#include "sortformer_attention.cuh"

void attention(Workspace& w, int rows, int resident_blocks, cudaStream_t stream) {
    const int padded = (rows + 63) / 64 * 64;
    const auto layout = partition(rows, resident_blocks);
    // Keep theta_scale a kernel argument. Constant-folding log2(theta_scale)
    // changes RoPE's high-frequency columns relative to the SDK's device pow.
    rope_qkv<<<dim3(padded, heads), 32, 0, stream>>>(
        w.qkv.data, w.q.data, w.k.data, w.v.data, rows, padded, 0.7498942093324559f);
    flash_parts<<<dim3(layout.tiles, heads, layout.slots), 128, 0, stream>>>(
        w.q.data, w.k.data, w.v.data, w.flash.data, w.exponents.data, rows, padded, layout);
    merge_parts<<<dim3((rows + 3) / 4, heads), 256, 0, stream>>>(
        w.flash.data, w.exponents.data, w.attention.data, rows, padded, layout);
}

__global__ void conv_input(const float* projected, half* gathered, int rows, int padded) {
    constexpr int width=3*hidden;
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=padded*width) return;
    const int t=i/width, feature=i%width;
    const int source=t+feature/hidden-1;
    gathered[i]=__float2half(t<rows && source>=0 && source<rows ? projected[source*hidden+feature%hidden] : 0);
}

__global__ void conv_product(const half* x, const half* weights, float* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int input_width=3*hidden, output_width=8*hidden;
    const int t=blockIdx.y*16, c=16*(blockIdx.x*4+threadIdx.x/32);
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> fb;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.0f);
    for (int k=0;k<input_width;k+=16) {
        wmma::load_matrix_sync(fa,x+t*input_width+k,input_width);
        wmma::load_matrix_sync(fb,weights+c*input_width+k,input_width);
        wmma::mma_sync(acc,fa,fb,acc);
    }
    wmma::store_matrix_sync(out+t*output_width+c,acc,output_width,wmma::mem_row_major);
#else
    asm("trap;");
#endif
}

__global__ void add_relu(float* x, const float* bias, int size, int width) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<size) x[i]=fmaxf(0,x[i]+bias[i%width]);
}

// The small FP32 output matrices in the original checkpoint keep their native
// precision. We reuse the same tile in shared memory across 16 input rows.
template<bool Last>
__global__ void head_linear(const float* input, const float* weights, const float* bias,
                            float* output, int rows) {
    constexpr int width = Last ? 8 : hidden;
    const int tx=threadIdx.x, ty=threadIdx.y, row=blockIdx.y*16+ty, col=blockIdx.x*16+tx;
    __shared__ float x[16][16], w[16][17];
    float sum=0;
    for (int k=0;k<hidden;k+=16) {
        x[ty][tx]=row<rows ? input[row*hidden+k+tx] : 0;
        const int weight_col=blockIdx.x*16+ty;
        w[ty][tx]=weight_col<width ? weights[weight_col*hidden+k+tx] : 0;
        __syncthreads();
#pragma unroll
        for (int j=0;j<16;++j) sum=fmaf(x[ty][j],w[tx][j],sum);
        __syncthreads();
    }
    if (row<rows && col<width) {
        sum+=bias[col];
        output[row*width+col]=Last ? 1.0f/(1.0f+expf(-sum)) : fmaxf(sum,0);
    }
}

} // namespace

struct SortformerWindow::Impl {
    Linear stack, projection;
    std::array<Block,31> layers;
    Norm embed_norm, final_norm;
    DeviceBuffer<float> silence, conv_bias, hidden_weight, hidden_bias, output_weight, output_bias;
    DeviceBuffer<half> conv_weight, conv_patches;
    DeviceBuffer<float> padded_mel, conv_result, hidden_result;
    CacheScoring scoring;
    std::vector<float> mel_bank;
    Workspace workspace;

    const bool fp16;
    int resident_blocks;

    Impl(const std::string& path, SortformerProjection mode) : fp16(mode == SortformerProjection::cutlass_fp16) {
        SortformerGguf f(path);
        if (f.string("sortformer.version")!="v3" ||
            f.string("sortformer.encoder.type")!="transformer_rope" ||
            f.string("sortformer.encoder.subsampling_type")!="feature_stacking" ||
            f.integer("sortformer.encoder.n_layers")!=31 || f.integer("sortformer.encoder.d_model")!=channels ||
            f.integer("sortformer.encoder.n_heads")!=heads || f.integer("sortformer.encoder.d_ff")!=2048 ||
            f.integer("sortformer.encoder.subsampling_factor")!=8 || f.integer("sortformer.encoder.feat_in")!=128 ||
            f.integer("sortformer.num_speakers")!=8 || f.integer("sortformer.upsample_factor")!=8 ||
            f.integer("sortformer.output_subsampling_factor")!=1 || !f.boolean("sortformer.high_resolution") ||
            !f.boolean("sortformer.learnable_silence") || !f.boolean("sortformer.encoder.pre_block_norm") ||
            f.boolean("sortformer.encoder.qk_norm") || f.boolean("sortformer.encoder.qkv_bias") ||
            f.real("sortformer.encoder.rope_base")!=10000.0f || f.real("sortformer.encoder.rotary_fraction")!=1.0f)
            throw std::runtime_error("Unsupported Nemotron diarizer architecture");
        if (f.integer("sortformer.preprocessor.sample_rate") != 16000 ||
            f.integer("sortformer.preprocessor.n_fft") != 512 ||
            f.integer("sortformer.preprocessor.features") != 128 ||
            f.real("sortformer.preprocessor.window_size") != 0.025f ||
            f.real("sortformer.preprocessor.window_stride") != 0.01f ||
            f.real("sortformer.preprocessor.preemph") != 0.97f ||
            f.real("sortformer.preprocessor.log_zero_guard") != 0x1p-24f ||
            f.string("sortformer.preprocessor.normalize") != "NA")
            throw std::runtime_error("Unsupported Nemotron diarizer frontend");
        cudaDeviceProp hardware{};
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&hardware,device));
        resident_blocks = 2 * hardware.multiProcessorCount;
        if (hardware.major<8) throw std::runtime_error("Native Q8 diarization requires CUDA SM80 or later");
        CUDA_CHECK(cudaFuncSetAttribute(skq8_gemm_local,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        SKQ8_STAGES*SKQ8_STAGE_BYTES));
        scoring.silence_rows_per_speaker=int(f.integer("sortformer.scoring.spkcache_sil_frames_per_spk"));
        scoring.probability_floor=f.real("sortformer.scoring.pred_score_threshold");
        scoring.latest_boost=f.real("sortformer.scoring.scores_boost_latest");
        scoring.strong_rate=f.real("sortformer.scoring.strong_boost_rate");
        scoring.weak_rate=f.real("sortformer.scoring.weak_boost_rate");
        scoring.min_positive_rate=f.real("sortformer.scoring.min_pos_scores_rate");
        mel_bank.resize(128*257);
        memcpy(mel_bank.data(),f.tensor("preprocessor.fb",0,{257,128}),mel_bank.size()*sizeof(float));
        silence.load(f.tensor("learnable_sil_emb",0,{channels}),channels);
        embed_norm.load(f,"encoder.embed_norm");
        final_norm.load(f,"encoder.final_norm");
        stack.load(f,"encoder.pre_encode.proj",1024,channels,false);
        DeviceBuffer<uint8_t> staging;
        auto* expanded_staging = fp16 ? &staging : nullptr;
        for (size_t i=0;i<layers.size();++i) {
            const std::string prefix="encoder.layers."+std::to_string(i)+".";
            auto& layer=layers[i];
            layer.attention_norm.load(f,prefix+"norm1");
            layer.ff_norm.load(f,prefix+"norm2");
            layer.qkv.load(f,prefix+"attn.w_qkv",channels,3*channels,false,expanded_staging);
            layer.attention_out.load(f,prefix+"attn.out_proj",channels,channels,true,expanded_staging);
            layer.ff_in.load(f,prefix+"ffn.net.0",channels,2048,true,expanded_staging);
            layer.ff_out.load(f,prefix+"ffn.net.3",2048,channels,true,expanded_staging);
        }
        projection.load(f,"encoder_proj",channels,hidden,true);
        const auto* raw=f.tensor("subpixel_upsample.weight",1,{3,hidden,8*hidden});
        std::vector<uint16_t> conv(size_t(8*hidden)*hidden*3);
        for (int out=0;out<8*hidden;++out)
            for (int tap=0;tap<3;++tap)
                for (int in=0;in<hidden;++in)
                    memcpy(&conv[(out*3+tap)*hidden+in],raw+2*((out*hidden+in)*3+tap),2);
        conv_weight.load(conv.data(),conv.size());
        conv_bias.load(f.tensor("subpixel_upsample.bias",0,{8*hidden}),8*hidden);
        hidden_weight.load(f.tensor("head.first_hidden_to_hidden.weight",0,{hidden,hidden}),hidden*hidden);
        hidden_bias.load(f.tensor("head.first_hidden_to_hidden.bias",0,{hidden}),hidden);
        output_weight.load(f.tensor("head.single_hidden_to_spks.weight",0,{hidden,8}),hidden*8);
        output_bias.load(f.tensor("head.single_hidden_to_spks.bias",0,{8}),8);
        // The first caller may use a nonblocking stream. Pageable host uploads
        // and optional Q8 expansion run on the initialization stream.
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void reserve(int max_mel, int max_state) {
        if (max_mel <= 0 || max_mel > 40000 || max_state < 0 ||
            max_state > 5000 - (max_mel + 7) / 8)
            throw std::invalid_argument("Invalid native Sortformer workspace shape");
        const int window = (max_mel + 7) / 8;
        const int rows = max_state + window;
        const int padded = (rows + 15) / 16 * 16;
        workspace.reserve(rows,fp16,resident_blocks);
        conv_patches.reserve(size_t(padded) * 3 * hidden);
        conv_result.reserve(size_t(padded) * 8 * hidden);
        hidden_result.reserve(size_t(rows) * 8 * hidden);
        padded_mel.reserve(size_t(window) * 1024);
    }

    void forward(const float* mel, int n, const float* state, int s,
                 float* embs, float* probabilities, cudaStream_t stream) {
        if (!mel || !embs || !probabilities || n<=0 || n>40000 || s<0 || (s && !state))
            throw std::invalid_argument("Invalid native Sortformer window");
        const int new_rows=(n+7)/8;
        if (s>5000-new_rows) throw std::invalid_argument("Sortformer window exceeds its positional limit");
        const int rows=s+new_rows, padded=(rows+15)/16*16;
        auto& w=workspace;
        reserve(n, s);
        if (n%8) {
            CUDA_CHECK(cudaMemcpyAsync(padded_mel.data,mel,size_t(n)*128*sizeof(float),cudaMemcpyDeviceToDevice,stream));
            CUDA_CHECK(cudaMemsetAsync(padded_mel.data+size_t(n)*128,0,(8-n%8)*128*sizeof(float),stream));
            mel=padded_mel.data;
        }
        linear(stack,mel,embs,new_rows,w,stream);
        if (s) CUDA_CHECK(cudaMemcpyAsync(w.norm.data,state,size_t(s)*channels*sizeof(float),
                                          cudaMemcpyDeviceToDevice,stream));
        CUDA_CHECK(cudaMemcpyAsync(w.norm.data+size_t(s)*channels,embs,size_t(new_rows)*channels*sizeof(float),
                                   cudaMemcpyDeviceToDevice,stream));
        normalize(embed_norm,w.norm.data,w.residual.data,rows,stream);
        for (const auto& layer:layers) {
            normalize(layer.attention_norm,w.residual.data,w.norm.data,rows,stream);
            linear(layer.qkv,w.norm.data,w.qkv.data,rows,w,stream);
            attention(w,rows,resident_blocks,stream);
            linear(layer.attention_out,w.attention.data,w.norm.data,rows,w,stream);
            residual_add<<<blocks(rows*channels),256,0,stream>>>(w.residual.data,w.norm.data,rows*channels);
            normalize(layer.ff_norm,w.residual.data,w.norm.data,rows,stream);
            linear(layer.ff_in,w.norm.data,w.ff.data,rows,w,stream);
            erf_gelu<<<blocks(rows*2048),256,0,stream>>>(w.ff.data,rows*2048);
            linear(layer.ff_out,w.ff.data,w.norm.data,rows,w,stream);
            residual_add<<<blocks(rows*channels),256,0,stream>>>(w.residual.data,w.norm.data,rows*channels);
        }
        normalize(final_norm,w.residual.data,w.norm.data,rows,stream);
        linear(projection,w.norm.data,w.projected.data,rows,w,stream);
        conv_input<<<blocks(size_t(padded)*3*hidden),256,0,stream>>>(w.projected.data,conv_patches.data,rows,padded);
        conv_product<<<dim3(8*hidden/64,padded/16),128,0,stream>>>(conv_patches.data,conv_weight.data,conv_result.data);
        add_relu<<<blocks(size_t(rows)*8*hidden),256,0,stream>>>(conv_result.data,conv_bias.data,rows*8*hidden,8*hidden);
        head_linear<false><<<dim3(hidden/16,(rows*8+15)/16),dim3(16,16),0,stream>>>(
            conv_result.data,hidden_weight.data,hidden_bias.data,hidden_result.data,rows*8);
        head_linear<true><<<dim3(1,(rows*8+15)/16),dim3(16,16),0,stream>>>(
            hidden_result.data,output_weight.data,output_bias.data,probabilities,rows*8);
        CUDA_CHECK(cudaPeekAtLastError());
    }
};

SortformerWindow::SortformerWindow(const std::string& path, SortformerProjection projection)
    : impl_(std::make_unique<Impl>(path,projection)) {}
SortformerWindow::~SortformerWindow()=default;
const float* SortformerWindow::learned_silence() const { return impl_->silence.data; }
const float* SortformerWindow::mel_filterbank() const { return impl_->mel_bank.data(); }
const CacheScoring& SortformerWindow::scoring() const { return impl_->scoring; }
void SortformerWindow::reserve(int max_mel_frames, int max_state_frames) {
    impl_->reserve(max_mel_frames, max_state_frames);
}
void SortformerWindow::forward(const float* mel, int mel_frames, const float* state, int state_frames,
                               float* embeddings, float* probabilities, cudaStream_t stream) {
    impl_->forward(mel,mel_frames,state,state_frames,embeddings,probabilities,stream);
}

} // namespace paraketto::diarization

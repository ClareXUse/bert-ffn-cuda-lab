// Standalone CUDA measurement. Each process measures exactly one mode/shape.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "../工具/kernel.cu"

#define CUDA_OK(call) do { const cudaError_t e=(call); if(e!=cudaSuccess) { \
    std::cerr << #call << ": " << cudaGetErrorString(e) << " line=" << __LINE__ << '\n'; \
    std::exit(10); } } while(0)

__global__ void add_bias(const float* x, const float* b, float* tmp, int n, int h) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) tmp[i]=x[i]+b[i%h];
}
__global__ void relu(const float* tmp, float* y, int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=tmp[i]>0.f ? tmp[i] : 0.f;
}

int main(int argc, char** argv) {
    if(argc!=6) { std::cerr << "mode tokens hidden warmup samples\n"; return 2; }
    const std::string mode=argv[1];
    if(mode!="base" && mode!="candidate") return 2;
    int tokens,h,warmup,samples;
    try { tokens=std::stoi(argv[2]); h=std::stoi(argv[3]);
          warmup=std::stoi(argv[4]); samples=std::stoi(argv[5]); }
    catch(...) { return 2; }
    if(tokens<1 || h<1 || tokens>10000000/h || warmup<0 || samples<1 || samples>1000000) return 2;
    const int n=tokens*h, guard=128, block=128, blocks=(n+block-1)/block;
    cudaDeviceProp prop{}; CUDA_OK(cudaGetDeviceProperties(&prop,0));
    int runtime=0,driver=0; CUDA_OK(cudaRuntimeGetVersion(&runtime)); CUDA_OK(cudaDriverGetVersion(&driver));
    std::cerr << "device=" << prop.name << " cc=" << prop.major << '.' << prop.minor
              << " runtime=" << runtime << " driver=" << driver << " block=" << block
              << " tmp_bytes=" << (mode=="base"?n*sizeof(float):0) << '\n';
    std::vector<float> x(n), b(h), ref(n), out(n+2*guard,-9876.5f);
    for(int j=0;j<h;++j) b[j]=float(j%13-6)/16;
    for(int i=0;i<n;++i) { x[i]=float(i%97-48)/32; ref[i]=std::max(0.f,x[i]+b[i%h]); }
    float *dx=nullptr,*db=nullptr,*dy=nullptr,*tmp=nullptr;
    CUDA_OK(cudaMalloc(&dx,n*sizeof(float))); CUDA_OK(cudaMalloc(&db,h*sizeof(float)));
    CUDA_OK(cudaMalloc(&dy,out.size()*sizeof(float)));
    if(mode=="base") CUDA_OK(cudaMalloc(&tmp,n*sizeof(float)));
    CUDA_OK(cudaMemcpy(dx,x.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(db,b.data(),h*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dy,out.data(),out.size()*sizeof(float),cudaMemcpyHostToDevice));
    cudaStream_t stream; CUDA_OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t start,stop; CUDA_OK(cudaEventCreate(&start)); CUDA_OK(cudaEventCreate(&stop));
    auto launch=[&]() {
        if(mode=="base") {
            add_bias<<<blocks,block,0,stream>>>(dx,db,tmp,n,h);
            relu<<<blocks,block,0,stream>>>(tmp,dy+guard,n);
        } else bias_relu<<<blocks,block,0,stream>>>(dx,db,dy+guard,n,h);
    };
    auto verify=[&]() {
        CUDA_OK(cudaMemcpy(out.data(),dy,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
        float error=0;
        for(int i=0;i<int(out.size());++i) {
            const float expected=i>=guard && i<guard+n ? ref[i-guard] : -9876.5f;
            if(!std::isfinite(out[i]) || std::abs(out[i]-expected)>1e-6f) {
                std::cerr << "FAIL index=" << i-guard << " expected=" << expected << " actual=" << out[i] << '\n';
                std::exit(4);
            }
            error=std::max(error,std::abs(out[i]-expected));
        }
        return error;
    };
    launch(); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaStreamSynchronize(stream));
    const float before=verify();
    // Both paths complete allocation, initialization and a correctness launch first.
    for(int i=0;i<warmup;++i) launch();
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> device_us(samples);
    std::vector<double> wall_us(samples);
    for(int i=0;i<samples;++i) {
        const auto t0=std::chrono::steady_clock::now();
        CUDA_OK(cudaEventRecord(start,stream));
        launch();
        CUDA_OK(cudaEventRecord(stop,stream)); CUDA_OK(cudaEventSynchronize(stop));
        const auto t1=std::chrono::steady_clock::now();
        float ms=0; CUDA_OK(cudaEventElapsedTime(&ms,start,stop));
        device_us[i]=ms*1000;
        wall_us[i]=std::chrono::duration<double,std::micro>(t1-t0).count();
    }
    CUDA_OK(cudaGetLastError());
    const float error=std::max(before,verify());
    std::cout << "trial,device_us,host_wall_us,max_abs\n" << std::setprecision(10);
    for(int i=0;i<samples;++i) std::cout << i << ',' << device_us[i] << ',' << wall_us[i] << ',' << error << '\n';
    CUDA_OK(cudaEventDestroy(start)); CUDA_OK(cudaEventDestroy(stop)); CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(dx)); CUDA_OK(cudaFree(db)); CUDA_OK(cudaFree(dy));
    if(tmp) CUDA_OK(cudaFree(tmp));
}

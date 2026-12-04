// Real CUDA checks separate from timing: poison output before every launch.
// Includes the exact production kernels, but computes reference by row/column.
#define main week02_benchmark_main
#include "gpu_bench.cu"
#undef main
#include <cstdint>

int main() {
    const std::vector<std::pair<int,int>> shapes = {
        {1,1},{1,127},{1,128},{1,129},{7,769},
        {1,768},{64,768},{256,1024},{3,7},{2,63},{2,64},{2,65},
        {3,255},{3,256},{3,257},{1,513},{5,1023},{5,1024},{5,1025}};
    int cases=0;
    for(const auto shape:shapes) for(int pattern=0;pattern<6;++pattern) {
        const int rows=shape.first,h=shape.second,n=rows*h,guard=128;
        std::vector<float> x(n),b(h),ref(n),out(n+2*guard),base(n);
        uint32_t rng=0x12345678u+unsigned(pattern*7919+n);
        auto random_value=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(int(rng%20001)-10000)/1000.f;};
        for(int j=0;j<h;++j) b[j]=pattern==0?0.f:random_value();
        for(int row=0;row<rows;++row) for(int col=0;col<h;++col) {
            const int i=row*h+col;
            switch(pattern) {
                case 0:x[i]=float((row+col)%3-1);break;
                case 1:x[i]=-b[col];break; // Exactly zero after cancellation.
                case 2:x[i]=-b[col]+0.00001f;break;
                case 3:x[i]=-b[col]-0.00001f;break;
                case 4:x[i]=row%2 ? -20.f : 20.f;break;
                default:x[i]=random_value();break;
            }
            const float sum=x[i]+b[col]; ref[i]=sum>0.f?sum:0.f;
        }
        float *dx,*db,*dy,*tmp;
        CUDA_OK(cudaMalloc(&dx,n*sizeof(float)));CUDA_OK(cudaMalloc(&db,h*sizeof(float)));
        CUDA_OK(cudaMalloc(&dy,out.size()*sizeof(float)));CUDA_OK(cudaMalloc(&tmp,n*sizeof(float)));
        CUDA_OK(cudaMemcpy(dx,x.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(db,b.data(),h*sizeof(float),cudaMemcpyHostToDevice));
        float max_error=0;
        for(int mode=0;mode<2;++mode) {
            std::fill(out.begin(),out.end(),-9876.5f);
            CUDA_OK(cudaMemcpy(dy,out.data(),out.size()*sizeof(float),cudaMemcpyHostToDevice));
            // Deliberately one additional block: even exact multiples test bounds.
            const int blocks=(n+127)/128+1;
            if(mode==0) {
                add_bias<<<blocks,128>>>(dx,db,tmp,n,h);
                relu<<<blocks,128>>>(tmp,dy+guard,n);
            } else bias_relu<<<blocks,128>>>(dx,db,dy+guard,n,h);
            CUDA_OK(cudaGetLastError());CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(out.data(),dy,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
            for(int i=0;i<int(out.size());++i) {
                const bool valid=i>=guard && i<guard+n;
                const float expected=valid?ref[i-guard]:-9876.5f;
                if(!std::isfinite(out[i]) || std::abs(out[i]-expected)>1e-6f) {
                    std::cerr<<"FAIL rows="<<rows<<" h="<<h<<" pattern="<<pattern<<" mode="<<mode<<" i="<<i-guard<<'\n';return 4;
                }
                if(valid) {
                    max_error=std::max(max_error,std::abs(out[i]-expected));
                    if(mode==0) base[i-guard]=out[i];
                    else if(out[i]!=base[i-guard]) {std::cerr<<"base/candidate mismatch\n";return 5;}
                }
            }
        }
        CUDA_OK(cudaFree(dx));CUDA_OK(cudaFree(db));CUDA_OK(cudaFree(dy));CUDA_OK(cudaFree(tmp));
        ++cases;
        std::cout<<"PASS rows="<<rows<<" h="<<h<<" pattern="<<pattern<<" max_abs="<<max_error<<" guards=256 extra_block=1\n";
    }
    std::cout<<"SUMMARY cases="<<cases<<" paths=2 checked_outputs="<<cases*2<<'\n';
}

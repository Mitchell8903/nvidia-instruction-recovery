// task: Cooperative groups Ridders' method for double, dynamic interval partitioning
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0 (double): initial guess lower bound
//         x1 (double): initial guess upper bound
//         func (double (*)(double)): function to find root of
// bounds: None
// launch: 1 block with 32 threads
extern "C" __global__ void kernel_entry(double x0, double x1, double (*func)(double)) {
    int tid = threadIdx.x;
    __shared__ double s_xmid;
    __shared__ double s_fxmid;

    if (tid == 0) {
        s_xmid = (x0 + x1) / 2.0;
        s_fxmid = func(s_xmid);
    }
    __syncthreads();

    while (tid < 31) {
        double fx0 = func(x0);
        double fx1 = func(x1);

        if ((fx0 * s_fxmid) < 0) {
            x1 = s_xmid;
            s_fxmid = fx1;
        } else {
            x0 = s_xmid;
        }

        s_xmid = (x0 + x1) / 2.0;
        fx0 = func(x0);
        fx1 = func(x1);

        if ((fx0 * s_fxmid) < 0) {
            x1 = s_xmid;
        } else {
            x0 = s_xmid;
        }

        __syncthreads();
    }
}

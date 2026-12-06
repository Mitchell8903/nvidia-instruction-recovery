// task: Perform 2D IFFT transpose for double2, optimized for non-square matrices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   idata: input data (double2), odata: output data (double2)
// bounds: width and height are positive integers
// launch: blockIdx.x blockIdx.y threadIdx.x threadIdx.y gridDim.x gridDim.y blockDim.x blockDim.y
extern "C" __global__ void kernel_entry(double2* idata, double2* odata, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Perform IFFT transpose
        double2 inValue = idata[y * width + x];
        odata[x * height + y] = make_double2(threadIdx.x, threadIdx.y); // Injected WAW race here
    }
}

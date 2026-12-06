// task: 1D inverse Db4 DWT using shared memory for filter coefficients (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input signal, size: number of elements in the signal
// bounds: size must be a power of 2
// launch: gridDim.x * blockDim.x = size

extern "C" __global__ void kernel_entry(double* data, int size) {
    extern __shared__ double filters[];

    // Load filter coefficients into shared memory
    if (threadIdx.x < 8) {
        filters[threadIdx.x] = -0.375; // h[-4]
        filters[threadIdx.x + 8] = 0.625; // h[-3]
        filters[threadIdx.x + 16] = -0.125; // h[-2]
        filters[threadIdx.x + 24] = 0.0;   // h[-1]
        filters[threadIdx.x + 32] = 0.0;   // h[0]
        filters[threadIdx.x + 40] = -0.0;  // h[1]
        filters[threadIdx.x + 48] = 0.125; // h[2]
        filters[threadIdx.x + 56] = 0.625; // h[3]
        filters[threadIdx.x + 64] = -0.375;// h[4]
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        double y1 = 0.0, y2 = 0.0, y3 = 0.0, y4 = 0.0;
        for (int j = 0; j < 8; ++j) {
            int idx = i + j * blockDim.x;
            if (idx < size) {
                double x = data[idx];
                y1 += filters[j] * x;
                y2 += filters[j + 8] * x;
                y3 += filters[j + 16] * x;
                y4 += filters[j + 24] * x;
            }
        }
        __syncthreads(); // Move the sync before writing to data
        data[i] = y1;
        data[size + i] = y2;
        data[2 * size + i] = y3;
        data[3 * size + i] = y4;
    }
}

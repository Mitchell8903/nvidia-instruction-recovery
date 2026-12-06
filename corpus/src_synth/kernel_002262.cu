// task: Compute 1D batched R2C float FFT to Hermitian planar output
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    __shared__ float shared_memory[512];

    // Thread index within block and block index within grid
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Compute global thread index
    long long gtid = bid * blockDim.x + tid;

    // Load input data into shared memory
    if (gtid < N) {
        shared_memory[tid] = input[gtid];
    } else {
        shared_memory[tid] = 0.0f;
    }

    // Compute FFT
    float real_part = 0.0f;
    float imag_part = 0.0f;
    for (int k = 0; k < N; k++) {
        float angle = -2 * M_PI * k * tid / N;
        real_part += shared_memory[k] * cos(angle); // Removed __syncthreads()
        imag_part -= shared_memory[k] * sin(angle);
    }

    // Write output to global memory
    if (tid < N) {
        output[2 * tid] = real_part;
        output[2 * tid + 1] = imag_part;
    }
}

// task: Float 1D Root Mean Square (RMS) energy per frame
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data (input array of floats), nframes (number of frames), stepsize (step size between elements in a frame)
// bounds: nframes * stepsz <= 2^31
// launch: gridDim.x = numBlocks, blockDim.x = blockSize

extern "C" __global__ void kernel_entry(float* data, int nframes, int stepsize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nframes * stepsize) return;

    float sum = 0.0f;
    for (int i = idx; i < idx + stepsize; i += blockDim.x * gridDim.x) {
        sum += data[i] * data[i];
    }

    __shared__ float sdata[256];
    int tid = threadIdx.x;

    if (tid < 128) {
        __syncthreads(); // Removed barrier
        sdata[tid] = sum;
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
    }

    if (tid == 0) {
        atomicAdd(data + nframes * stepsize, sdata[0]);
    }
}

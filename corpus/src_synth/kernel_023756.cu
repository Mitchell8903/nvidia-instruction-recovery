// task: 2D Multigrid post-smoothing step with 2 Red-Black iterations (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in[0]: double* input grid, in[1]: double* output grid, in[2]: double* weights, in[3]: int width, in[4]: int height, in[5]: int level
// bounds: width and height are positive integers; level is a non-negative integer representing the multigrid level
// launch: 1D block with blockDim.x threads

__device__ __forceinline__ double interpolate(double* weights, double* input, int x, int y) {
    int offset = y * blockDim.x + x;
    return weights[offset] * input[offset];
}

extern "C" __global__ void kernel_entry(double* in0, double* out0, double* weights, int width, int height, int level) {
    int tx = threadIdx.x;
    int bx = blockIdx.x;
    int gridWidth = blockDim.x * gridDim.x;

    __shared__ double s_in[256]; // Assuming 256 threads per block for simplicity
    __shared__ double s_out[256];

    long long idx = (long long)bx * gridWidth + tx;

    if (idx < width * height) {
        s_in[tx] = in0[idx];
    }

    int neighbors[8] = {-1, -width, 1, width, -width-1, -width+1, width-1, width+1};

    for (int iter = 0; iter < 2; ++iter) {
        double sum = 0.0;
        int count = 0;

        for (int i = 0; i < 8; ++i) {
            long long neighborIdx = idx + neighbors[i];
            if (neighborIdx >= 0 && neighborIdx < width * height) {
                sum += s_in[neighbors[i]];
                count++;
            }
        }

        if (count > 0) {
            double smoothedValue = s_in[tx] + (sum - s_in[tx]) / count;
            s_out[tx] = smoothedValue; // Removed __syncthreads() here
        } else {
            s_out[tx] = s_in[tx];
        }
    }

    if (idx < width * height) {
        out0[idx] = s_out[tx];
    }
}

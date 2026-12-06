// task: Protein active site feature extraction (int8, 3D convolution)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input int8 3D data cube
//         weights: pointer to the weights for the convolution
//         output: pointer to store the result of the convolution
// bounds: input dimensions are WxHxD, weights dimensions are kxkxk, stride is s
// launch: grid size should be ((W-k+1)/s) x ((H-k+1)/s) x ((D-k+1)/s), block size can be (1, 1, 1)
extern "C" __global__ void kernel_entry(int8_t* input, int8_t* weights, int32_t* output,
                                         int W, int H, int D, int k, int s) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= ((W - k + 1) / s) || idy >= ((H - k + 1) / s) || idz >= ((D - k + 1) / s)) {
        return;
    }

    int32_t sum = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            for (int l = 0; l < k; ++l) {
                const int in_idx = ((idx * s) + i) * H * D + ((idy * s) + j) * D + (idz * s) + l;
                const int wei_idx = i * k * k + j * k + l;
                sum += static_cast<int32_t>(input[in_idx]) * static_cast<int32_t>(weights[wei_idx]);
            }
        }
    }

    output[idx * ((H - k + 1) / s) * (D - k + 1) / s + idy * ((D - k + 1) / s) + idz] = sum; // Removed __syncthreads()
}

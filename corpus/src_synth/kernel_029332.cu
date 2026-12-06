// task: Apply skinned animation transform to float3 vertices with shared memory bone data
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vertices: input vertex positions, bones: input bone transformation matrices, weights: input bone weights, offsets: input bone offsets, output: output transformed vertices
// bounds: vertices is 3*N, bones is 4*4*M, weights is N*M, offsets is M, output is 3*N
// launch: grid-stride loop over vertices

extern "C" __global__ void kernel_entry(float* vertices, float* bones, float* weights, int* offsets, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = blockDim.x * gridDim.x;

    if (idx < 3 * (long long)offsets[0]) {
        __shared__ float shared_bones[4][4];
        if (threadIdx.x < 4) {
            for (int j = 0; j < 4; ++j) {
                shared_bones[j][threadIdx.x] = bones[offsets[threadIdx.y] * 16 + j * 4 + threadIdx.x];
            }
        }

        __syncthreads();

        float transformed[3] = {0.0f, 0.0f, 0.0f};
        for (int j = 0; j < offsets[0]; ++j) {
            float weight = weights[idx / 3 * offsets[0] + j];
            if (weight > 1e-6f) {
                transformed[0] += shared_bones[0][0] * vertices[idx] + shared_bones[0][1] * vertices[idx + 1] + shared_bones[0][2] * vertices[idx + 2] + shared_bones[0][3];
                transformed[1] += shared_bones[1][0] * vertices[idx] + shared_bones[1][1] * vertices[idx + 1] + shared_bones[1][2] * vertices[idx + 2] + shared_bones[1][3];
                transformed[2] += shared_bones[2][0] * vertices[idx] + shared_bones[2][1] * vertices[idx + 1] + shared_bones[2][2] * vertices[idx + 2] + shared_bones[2][3];
            }
        }

        output[idx] = transformed[0];
        output[idx + 1] = transformed[1];
        output[idx + 2] = transformed[2];
    }
}

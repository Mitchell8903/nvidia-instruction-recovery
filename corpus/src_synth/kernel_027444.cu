// task: JPEG 8x8 FDCT for Y, Cb, Cr planes simultaneously using multichannel texture (float4 input)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ycbcr_data: float4 input containing Y, Cb, Cr data
// bounds: none assumed, launch with grid-stride loop
// launch: one block per 8x8 tile

extern "C" __global__ void kernel_entry(float4* ycbcr_data) {
    __shared__ float shared[64];

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 8 || y >= 8) return;

    int idx = y * 8 + x;
    shared[idx] = ycbcr_data[idx].x; // Y
    shared[idx + 32] = ycbcr_data[idx].y; // Cb
    shared[idx + 48] = ycbcr_data[idx].z; // Cr

    __syncthreads();

    if (x == 0) {
        // FDCT for Y
        float y_fdct[8];
        for (int k = 0; k < 8; ++k) {
            float sum = 0.0f;
            for (int n = 0; n < 8; ++n) {
                sum += shared[n * 4 + k] * cos((2 * n + 1) * x * M_PI / 16);
            }
            y_fdct[k] = sum * sqrt(1.0f / 8);
        }

        // Store Y FDCT result
        for (int k = 0; k < 8; ++k) {
            shared[idx + k] = y_fdct[k]; // WAW race here
        }
    }

    if (y == 0) {
        // FDCT for Cb and Cr
        float cb_fdct[8], cr_fdct[8];
        for (int k = 0; k < 8; ++k) {
            float sum_cb = 0.0f, sum_cr = 0.0f;
            for (int n = 0; n < 8; ++n) {
                sum_cb += shared[n * 4 + 32 + k] * cos((2 * n + 1) * y * M_PI / 16);
                sum_cr += shared[n * 4 + 48 + k] * cos((2 * n + 1) * y * M_PI / 16);
            }
            cb_fdct[k] = sum_cb * sqrt(1.0f / 8);
            cr_fdct[k] = sum_cr * sqrt(1.0f / 8);
        }

        // Store Cb and Cr FDCT results
        for (int k = 0; k < 8; ++k) {
            shared[idx + 32 + k] = cb_fdct[k]; // WAW race here
            shared[idx + 48 + k] = cr_fdct[k]; // WAW race here
        }
    }

    __syncthreads();

    ycbcr_data[idx].x = shared[idx]; // Y
    ycbcr_data[idx].y = shared[idx + 32]; // Cb
    ycbcr_data[idx].z = shared[idx + 48]; // Cr
}

// task: Three-step search motion estimation for 16x16 block (SAD, uint8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int sad(const unsigned char* ref, const unsigned char* cur, int width, int ref_x, int ref_y) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int ref_val = ref[(ref_y + i) * width + ref_x + j];
            int cur_val = cur[i * width + j];
            sum += abs(ref_val - cur_val);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const unsigned char* ref_image, const unsigned char* cur_image, int width, int height, int range, int2* motion_vector) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int best_sad = INT_MAX;
    int2 best_mv = make_int2(0, 0);

    for (int dy = -range; dy <= range; ++dy) {
        for (int dx = -range; dx <= range; ++dx) {
            int ref_x = x + dx;
            int ref_y = y + dy;

            if (ref_x >= width || ref_x < 0 || ref_y >= height || ref_y < 0) continue;

            int current_sad = sad(ref_image, cur_image, width, ref_x, ref_y);
            if (current_sad < best_sad) {
                best_sad = current_sad;
                best_mv = make_int2(dx, dy);
            }
        }
    }

    // Remove the syncthreads to introduce a RAW race
    // __syncthreads();

    motion_vector[y * width + x] = best_mv;
}

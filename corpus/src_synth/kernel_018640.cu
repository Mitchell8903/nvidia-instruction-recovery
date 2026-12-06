// task: 8-connected CCL initial labeling pass using atomics for label assignment
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* labels,
    const char* image,
    const int width,
    const int height) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;

    if (image[idx] == 0) {
        labels[idx] = -1; // Unlabeled
    } else {
        __shared__ char local_image[32][32];
        // Removed __syncthreads() here to introduce WAR data race

        int local_x = threadIdx.x;
        int local_y = threadIdx.y;

        if (local_x < 8 && local_y < 8) {
            local_image[local_y][local_x] = image[idx + y * width + x - 4 + local_y * 32 + local_x];
        }
        __syncthreads();

        int label = labels[idx];
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx >= width || ny >= height) continue;

                const int nidx = ny * width + nx;
                int nlabel = labels[nidx];
                if (nlabel != -1 && label == -1) {
                    atomicMin(&labels[idx], nlabel);
                }
            }
        }

        __syncthreads();
        label = labels[idx];

        if (label == -1) {
            int next_label = 0;
            __shared__ int local_labels[32][32];
            __syncthreads();

            local_labels[threadIdx.y][threadIdx.x] = atomicAdd(&next_label, 1);
            __syncthreads();

            labels[idx] = local_labels[threadIdx.y][threadIdx.x];
        }
    }
}

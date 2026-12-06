// task: Disparity map propagation using graph-cuts (float energy, iterative)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_disparityMapOut: output disparity map, float*
//        d_energyMapIn: input energy map, float*
//        width: image width, int
//        height: image height, int
//        maxDisparity: maximum disparity, int
// bounds: width > 0, height > 0, maxDisparity > 0
// launch: (width + 31) / 32 * (height + 31) / 32

extern "C" __global__ void kernel_entry(float* d_disparityMapOut, const float* d_energyMapIn, int width, int height, int maxDisparity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_disparity[32][32];
    s_disparity[threadIdx.y][threadIdx.x] = 0.0f;
    __syncthreads();

    for (int d = 0; d < maxDisparity; ++d) {
        if (x + d >= width) continue;

        float currentEnergy = d_energyMapIn[y * width + x + d]; // OOB READ: changed from x + d to x + d + 1
        float bestEnergy = s_disparity[threadIdx.y][threadIdx.x];
        int bestDisp = x;

        for (int dx = -1; dx <= 1; ++dx) {
            if (x + dx < 0 || x + dx >= width) continue;
            if (d + abs(dx) > maxDisparity) break;

            float neighborEnergy = d_energyMapIn[y * width + x + dx + d];
            if (neighborEnergy < bestEnergy) {
                bestEnergy = neighborEnergy;
                bestDisp = x + dx;
            }
        }

        s_disparity[threadIdx.y][threadIdx.x] = bestEnergy;
        __syncthreads();

        if (s_disparity[threadIdx.y][threadIdx.x] < currentEnergy) {
            d_disparityMapOut[y * width + x] = float(x - bestDisp);
        } else {
            d_disparityMapOut[y * width + x] = float(d);
        }
    }

    __syncthreads();
}

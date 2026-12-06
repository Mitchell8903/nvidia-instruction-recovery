// task: Propagate agent influence to adjacent grid cells with specific falloff (int, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* influenceMap, int width, int height, int agentX, int agentY, float falloff) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    // Calculate the influence value
    float influence = 1.0f - falloff;

    // Propagate influence to adjacent cells
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        __shared__ char sharedInfluence[3][3];
        sharedInfluence[threadIdx.y + 1][threadIdx.x + 1] = influenceMap[idx];

        __syncthreads();

        // Update adjacent cells
        if (threadIdx.y == 0 && threadIdx.x > 0) {
            influenceMap[idx - width] += influence * falloff;
        }
        if (threadIdx.y == 0 && threadIdx.x < blockDim.x - 1) {
            influenceMap[idx + width] += influence * falloff;
        }
        if (threadIdx.y > 0 && threadIdx.x == 0) {
            influenceMap[idx - 1] += influence * falloff;
        }
        if (threadIdx.y < blockDim.y - 1 && threadIdx.x == blockDim.x - 1) {
            influenceMap[idx + 1] += influence * falloff;
        }
    }
}

// task: Reinforcement learning agent for grid control (policy evaluation, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   state[width*height], action[actions], reward[1]
// bounds: width > 0, height > 0, actions > 0
// launch: (block.x=width, block.y=height)

__device__ float get_reward(float* state, int width, int height, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        return state[y * width + x];
    } else {
        return -1.0f; // Out of bounds penalty
    }
}

__device__ float policy_evaluation(float* state, float* action, float reward, int width, int height) {
    __shared__ float shared_state[64][64];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        shared_state[threadIdx.y][threadIdx.x] = state[y * width + x];
    }

    __syncthreads();

    float result = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx != 0 || dy != 0) {
                int nx = x + dx;
                int ny = y + dy;
                float reward_next = get_reward(state, width, height, nx, ny);
                result += action[ny * width + nx] * reward_next;
            }
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(float* state, float* action, float* reward, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float value = policy_evaluation(state, action, reward[0], width, height);
        state[y * width + x] = value;
    }
}

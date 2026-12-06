// task: Agent-based model movement update (float, random walk, collision detection)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - float3*: positions of agents
// bounds: pos is allocated with size >= gridDim.x * blockDim.x * 4 (float3)
// launch: each thread updates one agent's position

extern "C" __global__ void kernel_entry(float3* pos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    float3& agentPos = pos[idx];

    // Random walk
    float dx = (__sinf((float)idx * 12.34f) - 0.5f) * 0.1f;
    float dy = (__cosf((float)idx * 12.35f) - 0.5f) * 0.1f;

    // Bounds check
    if (agentPos.x < 0.0f) agentPos.x = 0.0f;
    if (agentPos.x > 100.0f) agentPos.x = 100.0f;
    if (agentPos.y < 0.0f) agentPos.y = 0.0f;
    if (agentPos.y > 100.0f) agentPos.y = 100.0f;

    agentPos.x += dx;
    agentPos.y += dy;
}

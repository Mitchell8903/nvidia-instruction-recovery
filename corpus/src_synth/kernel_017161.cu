// task: Store history of rigid body states for rollback physics (float3 pos, vel, float4 quat, ang_vel, ring buffer)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float3* pos_history, 
    float3* vel_history, 
    float4* quat_history, 
    float3* ang_vel_history,
    int history_size, 
    int current_index, 
    float3 pos, 
    float3 vel, 
    float4 quat, 
    float3 ang_vel)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < history_size) {
        pos_history[idx] = pos;
        vel_history[idx] = vel;  // Removed __syncthreads()
        quat_history[idx] = quat;
        ang_vel_history[idx] = ang_vel;
    }
}

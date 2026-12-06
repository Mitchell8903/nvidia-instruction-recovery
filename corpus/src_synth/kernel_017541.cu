// task: Cooperative group gather of joint angles for shared memory processing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   joint_angles - pointer to input array of joint angles [float]
// bounds: gridDim.x = number of joints, blockDim.x = 1
// launch: one block per joint

extern "C" __global__ void kernel_entry(float* joint_angles) {
    long long joint_id = blockIdx.x;
    
    if (joint_id < gridDim.x) {
        // Shared memory to store the joint angles
        __shared__ float shared_joint_angles[1];
        
        // Copy the joint angle from global to shared memory
        shared_joint_angles[0] = joint_angles[joint_id];
        // Removed __syncthreads(); here
        
        // Example processing: compute the square of the joint angle
        float squared_angle = shared_joint_angles[0] * shared_joint_angles[0];
        
        // Store the result back (if needed)
        joint_angles[joint_id] = squared_angle; // Uncomment if necessary
        
        // Ensure all threads are done before exiting
        __syncthreads();
    }
}

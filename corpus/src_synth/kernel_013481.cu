// task: Compute average color for a 3D volume region (float4)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to float4 input volume data, dimx, dimy, dimz: dimensions of the volume
// bounds: dimx > 0, dimy > 0, dimz > 0
// launch: grid-stride loop over all elements in the volume

__device__ float4 average_color(float4* data, int dimx, int dimy, int dimz) {
    float4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
    int count = 0;
    
    // Iterate over the volume elements
    for (int z = blockIdx.z * blockDim.z + threadIdx.z; z < dimz; z += blockDim.z * gridDim.z) {
        for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < dimy; y += blockDim.y * gridDim.y) {
            for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < dimx; x += blockDim.x * gridDim.x) {
                int index = z * dimx * dimy + y * dimx + x;
                
                // Bounds check
                if (index >= 0 && index < dimx * dimy * dimz) {
                    sum.x += data[index].x;
                    sum.y += data[index].y;
                    sum.z += data[index].z;
                    sum.w += data[index].w;
                    count++;
                }
            }
        }
    }
    
    // Calculate the average color
    float4 avg = sum;
    if (count > 0) {
        avg.x /= count;
        avg.y /= count;
        avg.z /= count;
        avg.w /= count;
    }
    
    // Reduce the sums across all threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum.x += __shfl_xor_sync(0xFFFFFFFF, sum.x, s);
            sum.y += __shfl_xor_sync(0xFFFFFFFF, sum.y, s);
            sum.z += __shfl_xor_sync(0xFFFFFFFF, sum.z, s);
            sum.w += __shfl_xor_sync(0xFFFFFFFF, sum.w, s);
        }
    }
    
    // Write the result without synchronization
    avg.x /= dimx * dimy * dimz;
    avg.y /= dimx * dimy * dimz;
    avg.z /= dimx * dimy * dimz;
    avg.w /= dimx * dimy * dimz;
    return avg;
}

extern "C" __global__ void kernel_entry(float4* data, float4* output, int dimx, int dimy, int dimz) {
    *output = average_color(data, dimx, dimy, dimz);
}

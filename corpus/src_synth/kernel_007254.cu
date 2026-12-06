// task: Apply slip wall boundary conditions for velocity (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel: input/output velocity field, dimx: width, dimy: height, dimz: depth
// bounds: dimx > 0, dimy > 0, dimz > 0
// launch: grid-stride loop with (dimx*dimy*dimz) threads

__device__ float3 slip_wall(float3 vel, int x, int y, int z, int dimx, int dimy) {
    if (x == 0) {
        return make_float3(0.0f, vel.y, vel.z);
    }
    return vel;
}

extern "C" __global__ void kernel_entry(float* vel, int dimx, int dimy, int dimz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(dimx * dimy * dimz)) {
        int x = static_cast<int>(idx % dimx);
        int y = static_cast<int>((idx / dimx) % dimy);
        int z = static_cast<int>(idx / (dimx * dimy));
        
        float3 v;
        if (threadIdx.x < 16) {
            v = slip_wall(make_float3(vel[idx*3], vel[idx*3+1], vel[idx*3+2]), x, y, z, dimx, dimy);
        }
        __syncthreads();
        vel[idx*3] = v.x;
        vel[idx*3+1] = v.y;
        vel[idx*3+2] = v.z;
    }
}

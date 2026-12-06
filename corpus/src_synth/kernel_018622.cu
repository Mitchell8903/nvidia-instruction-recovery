// task: 3D Dilation on a 3D binary volume (26-connected) using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputVolume - pointer to the input 3D volume, outputVolume - pointer to the output 3D volume, width - width of the volume, height - height of the volume, depth - depth of the volume
// bounds: width > 0, height > 0, depth > 0
// launch: threads per block: (16, 16, 1)
extern "C" __global__ void kernel_entry(char* inputVolume, char* outputVolume, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        char dilatedValue = 0;
        __shared__ char sharedVolume[17][17][17];
        const int halfBlock = 8;

        // Load data into shared memory
        for (int i = -halfBlock; i <= halfBlock; ++i) {
            for (int j = -halfBlock; j <= halfBlock; ++j) {
                for (int k = -halfBlock; k <= halfBlock; ++k) {
                    int sx = x + i;
                    int sy = y + j;
                    int sz = z + k;
                    if (sx >= 0 && sx < width && sy >= 0 && sy < height && sz >= 0 && sz < depth) {
                        sharedVolume[i+halfBlock][j+halfBlock][k+halfBlock] = inputVolume[sz * width * height + sy * width + sx];
                    } else {
                        sharedVolume[i+halfBlock][j+halfBlock][k+halfBlock] = 0;
                    }
                }
            }
        }

        // Perform dilation
        for (int i = -8; i <= 8; ++i) {
            for (int j = -8; j <= 8; ++j) {
                for (int k = -8; k <= 8; ++k) {
                    dilatedValue |= sharedVolume[i+halfBlock][j+halfBlock][k+halfBlock];
                }
            }
        }

        // Write result to output volume
        if (threadIdx.x < 16) { __syncthreads(); }  // Divergent barrier
        outputVolume[z * width * height + y * width + x] = dilatedValue;
    }
}

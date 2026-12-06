// task: Convert scene data to a texture atlas for efficient access (float4, texture packing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sceneData: pointer to float4 array of scene data, 
//        atlasSize: int representing the size of the texture atlas,
//        numElements: int representing the number of elements in sceneData
// bounds: sceneData is a valid pointer and points to an array of at least numElements elements.
// launch: gridDim.x * blockDim.x >= numElements
extern "C" __global__ void kernel_entry(float4* sceneData, float4* atlas, int atlasSize, int numElements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= numElements) {  // Injection: change "<" to "<="
        int x = index % atlasSize;
        int y = index / atlasSize;
        int offset = y * atlasSize + x;
        atlas[offset] = sceneData[index];
    }
}

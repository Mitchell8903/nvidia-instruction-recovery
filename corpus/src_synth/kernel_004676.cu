// task: Sort `float` array where input is a compact array, output is scattered sorted array (permutation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   values - input float array, sortedValues - output sorted float array, indices - output permutation indices, numElements - number of elements to sort
// bounds: values and indices arrays have at least numElements elements each
// launch: grid size * block size must be at least numElements

extern "C" __global__ void kernel_entry(float* values, float* sortedValues, int* indices, int numElements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numElements) {
        // Initialize min value and index
        float minValue = values[idx];
        int minIndex = idx;
        
        // Find minimum value in the remaining elements
        for (int i = idx; i <= numElements; ++i) {  // Out-of-bounds read introduced here
            if (values[i] < minValue) {
                minValue = values[i];
                minIndex = i;
            }
        }
        
        // Swap found minimum element with current element
        sortedValues[idx] = minValue;
        indices[idx] = minIndex;
    }
}

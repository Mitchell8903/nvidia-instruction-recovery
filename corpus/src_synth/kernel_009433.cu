// task: Parse CIGAR strings to extract aligned segment lengths.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   cigarData - pointer to array of CIGAR strings
//         numStrings - number of CIGAR strings in the array
//         result - output array to store parsed segment lengths
// bounds: none (assumes valid CIGAR strings)
// launch: grid-stride loop, 1 block per string
extern "C" __global__ void kernel_entry(const char* cigarData, int numStrings, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numStrings) {
        const char* cigar = cigarData + idx;
        long long length = 0;
        
        while (*cigar != '\0') {
            int opLen = 0;
            
            // Parse the operation length
            while (*cigar >= '0' && *cigar <= '9') {
                opLen = opLen * 10 + (*cigar - '0');
                cigar++;
            }
            
            // Apply the operation to the length
            switch (*cigar) {
                case 'M':
                case '=':
                case 'X':
                    length += opLen;
                    break;
                case 'I':
                case 'D':
                    length = 0; // Reset segment length for insertions and deletions
                    break;
                default:
                    // Ignore other operations
                    break;
            }
            
            cigar++;
        }
        
        result[idx] = (int)length;
    }
}

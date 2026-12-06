// task: Extract all values from a JSON array into a list of char[N] strings.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputJson: pointer to JSON string, lenInput: length of JSON string, N: size of each string in list
// bounds: inputJson must be a valid JSON array with strings; lenInput > 0, N > 0
// launch: grid size (number of blocks) = ceil(lenInput / blockDim.x); block size = blockDim.x

extern "C" __global__ void kernel_entry(char* inputJson, int lenInput, char** outputList, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < lenInput) {
        // Find start and end of the string at index
        long long startIndex = idx;
        while (startIndex > 0 && inputJson[startIndex - 1] != '[' && inputJson[startIndex - 1] != ' ') startIndex--;
        long long endIndex = idx;
        while (endIndex < lenInput && inputJson[endIndex] != ',' && inputJson[endIndex] != ']') endIndex++;

        // Copy the string to outputList
        int strLength = endIndex - startIndex + 1;
        if (strLength > N) strLength = N;

        // Race condition introduced: missing __syncthreads()
        for (int i = 0; i < strLength; i++) {
            outputList[idx][i] = inputJson[startIndex + i];
        }
    }
}

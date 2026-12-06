// task: Priority queue insertion for watershed propagation (single block scope)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pq: pointer to priority queue data (char[3*n]), n: number of elements, value: char to insert
// bounds: 0 <= n < 2^31, pq is allocated for at least 3*n bytes
// launch: 1 block, 1 thread

__device__ __forceinline__ void insertPriorityQueue(char* pq, int n, char value) {
    long long idx = n;
    while (idx > 0 && value < pq[(idx - 1) * 3]) {
        pq[idx * 3] = pq[(idx - 1) * 3];
        pq[idx * 3 + 1] = pq[(idx - 1) * 3 + 1];
        pq[idx * 3 + 2] = pq[(idx - 1) * 3 + 2];
        idx--;
    }
    pq[idx * 3] = value; // Injected WAW data race here
    pq[idx * 3 + 1] = 0;
    pq[idx * 3 + 2] = 0;
}

extern "C" __global__ void kernel_entry(char* pq, int n, char value) {
    insertPriorityQueue(pq, n, value);
}

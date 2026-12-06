// task: Iterative merge sort by custom struct member (e.g. `struct {int x, y;}` by `y`)
// injection_type: waw_data_race

// args:   arr - input array to be sorted, n - number of elements in the array, stride - stride for comparison and swapping
// bounds: 0 <= i < n, stride > 0
// launch: gridDim.x * blockDim.x >= n

struct Element {
    int x;
    int y;
};

__device__ void swap(Element* a, Element* b) {
    Element temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(Element* arr, int n, int stride) {
    if (threadIdx.x >= n) return;

    // Grid-stride loop to ensure each element is accessed
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (i + stride < n && arr[i].y > arr[i + stride].y) {
            swap(&arr[i], &arr[i + stride]);
        }
    }

    __syncthreads();

    // Iterative merge sort
    for (int s = 2 * stride; s <= n; s *= 2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
            int mid = min(i + s / 2, n);
            if (mid - i >= stride && arr[i + stride].y > arr[mid].y) {
                // Inject WAW data race
                arr[i + stride].y = arr[mid].y; // Replace atomicCAS with non-atomic write
            }
        }

        __syncthreads();
    }
}

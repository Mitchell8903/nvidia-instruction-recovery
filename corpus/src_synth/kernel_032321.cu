// task: Calculate labor cost per order picked (float, time-based, element-wise).
// injection_type: oob_read

// args:   float* costs - output array for labor costs, float* times - input array of picking times, float rate - hourly rate per picker, int numOrders - number of orders to process
// bounds: numOrders > 0
// launch: grid-stride loop; each thread processes one order

extern "C" __global__ void kernel_entry(float* costs, float* times, float rate, int numOrders) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numOrders) {  // Introduce out-of-bounds read by changing < to <=
        costs[idx] = times[idx] * rate;  // This will access costs[numOrders], which is out of bounds
    }
}

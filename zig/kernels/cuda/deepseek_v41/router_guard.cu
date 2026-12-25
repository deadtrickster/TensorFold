// TF_DSV41_NON_BOS_GUARD's router image: router_gemv.cu with a position a row (bias_of); the ordinary image is untouched.
// Ported from ashhart/TensorFold bff83f21cb (Apache-2.0; its issue #10967), after sgl-project/sglang#58929.
#define TF_DS_NON_BOS_ROUTE 1
#include "router_gemv.cu"

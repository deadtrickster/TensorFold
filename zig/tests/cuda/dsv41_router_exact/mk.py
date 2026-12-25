# writes w.bin (bf16 [384, 5120] of layer L's gate, the engine's binding), bias.bin (fp32), x.bin (bf16 rows)
import json, struct, sys, torch
d, L, R, kind = "/model", int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
def get(name):
    f = f"{d}/{idx[name]}"
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n)); m = h[name]
        fh.seek(8 + n + m["data_offsets"][0]); raw = fh.read(m["data_offsets"][1] - m["data_offsets"][0])
    return torch.frombuffer(bytearray(raw), dtype={"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}[m["dtype"]]).reshape(m["shape"])
w = get(f"layers.{L}.ffn.gate.weight").to(torch.bfloat16)
b = get(f"layers.{L}.ffn.gate.bias").float()
torch.manual_seed(L * 7 + R)
if kind == "gauss": x = torch.randn(R, 5120)
elif kind == "heavy": x = torch.randn(R, 5120) * torch.distributions.StudentT(3.0).sample((R, 5120)).abs().clamp(max=50)
else:  # near-ties: rows built so two experts' scores nearly coincide
    x = torch.randn(R, 5120); x = x + 0.05 * (w[1].float() - w[2].float()).sign()
x = (x / x.pow(2).mean(1, keepdim=True).sqrt()).to(torch.bfloat16)
open("/out/w.bin", "wb").write(w.contiguous().view(torch.int16).numpy().tobytes())
open("/out/bias.bin", "wb").write(b.contiguous().numpy().tobytes())
open("/out/x.bin", "wb").write(x.contiguous().view(torch.int16).numpy().tobytes())
print("ok", w.shape, b.shape, x.shape)

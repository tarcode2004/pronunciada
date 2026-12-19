set -eu
cd "$(dirname "$0")"
base='https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ar_eg'
for n in train dev test; do
(
 curl -fLsS --retry 3 "$base/$n.tsv" -o "$n.tsv"
 curl -fLsS --retry 3 "$base/audio/$n.tar.gz?download=true" -o "$n.tar.gz"
) &
done
wait

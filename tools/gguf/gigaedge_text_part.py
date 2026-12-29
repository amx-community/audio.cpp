#!/usr/bin/env python3
"""Cut the text part out of a GigaEdge TTS GGUF.

The result is enough for the text normalizer "gigaedge_tts" of other models (text_normalizers in a server config): the
stress and homograph models with every embedded file, licenses included. It cannot speak. The tensors are copied as they
are, so the text comes out the same as with the whole file.

    python tools/gguf/gigaedge_text_part.py gigaedge-tts-f32.gguf gigaedge-text-ru-f32.gguf
"""
import argparse
import struct
from pathlib import Path

TEXT_MODELS = ("ts.", "th.", "th2.")
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, size):
        out = self.data[self.at:self.at + size]
        if len(out) != size:
            raise SystemExit("the GGUF is cut short")
        self.at += size
        return out

    def scalars(self, kind, count=1):
        return struct.unpack(f"<{count}{kind}", self.take(struct.calcsize("<" + kind) * count))

    def string(self):
        return bytes(self.take(self.scalars("Q")[0]))

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind != ARRAY:
            return self.scalars(SCALARS[kind])[0]
        item, count = self.scalars("I")[0], self.scalars("Q")[0]
        return item, [self.string() for _ in range(count)] if item == STRING else self.scalars(SCALARS[item], count)


def packed_string(value):
    return struct.pack("<Q", len(value)) + value


def packed(kind, value):
    if kind == STRING:
        return packed_string(value)
    if kind != ARRAY:
        return struct.pack("<" + SCALARS[kind], value)
    item, items = value
    body = b"".join(map(packed_string, items)) if item == STRING else struct.pack(f"<{len(items)}{SCALARS[item]}", *items)
    return struct.pack("<IQ", item, len(items)) + body


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    source = Reader(memoryview(args.source.read_bytes()))
    magic, version = source.scalars("I", 2)
    tensor_count, key_count = source.scalars("Q", 2)
    if magic != 0x46554747 or version != 3:
        raise SystemExit("not a GGUF of version 3")
    keys = {}
    for _ in range(key_count):
        name = source.string().decode()
        kind = source.scalars("I")[0]
        keys[name] = (kind, source.value(kind))
    if keys.get("audiocpp.model_spec.family", (0, b""))[1] != b"gigaedge_tts":
        raise SystemExit("not a GigaEdge TTS GGUF")
    tensors = []
    for _ in range(tensor_count):
        stored = source.string()
        shape = source.scalars("Q", source.scalars("I")[0])
        tensors.append((stored, shape, *source.scalars("I"), *source.scalars("Q")))
    alignment = keys.get("general.alignment", (4, 32))[1]
    start = (source.at + alignment - 1) // alignment * alignment
    offsets = sorted(t[3] for t in tensors) + [len(source.data) - start]
    size = {begin: end - begin for begin, end in zip(offsets, offsets[1:])}

    names = keys["audiocpp.tensor_names"][1][1]
    ranks = keys["audiocpp.tensor_ranks"][1][1]
    shapes = keys["audiocpp.tensor_shapes"][1][1]
    if not len(names) == len(ranks) == len(tensors) or sum(ranks) != len(shapes):
        raise SystemExit("the tensor tables of the GGUF do not match its tensors")
    kept, kept_shapes, at = [], [], 0
    for index, rank in enumerate(ranks):
        if names[index].decode().startswith(TEXT_MODELS):
            kept.append(index)
            kept_shapes += shapes[at:at + rank]
        at += rank
    if not kept:
        raise SystemExit("the GGUF has no text models")
    tables = {"names": [names[i] for i in kept], "ranks": [ranks[i] for i in kept], "shapes": kept_shapes}
    for table, items in tables.items():
        kind, (item, _) = keys["audiocpp.tensor_" + table]
        keys["audiocpp.tensor_" + table] = (kind, (item, items))
    keys["general.name"] = (STRING, b"gigaedge-text-ru")

    head = struct.pack("<IIQQ", magic, version, len(kept), len(keys))
    head += b"".join(packed_string(k.encode()) + struct.pack("<I", kind) + packed(kind, v) for k, (kind, v) in keys.items())
    offset, blobs = 0, []
    for index in kept:
        stored, shape, kind, begin = tensors[index]
        head += packed_string(stored) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset)
        blob = bytes(source.data[start + begin:start + begin + size[begin]])
        blob += b"\0" * (-len(blob) % alignment)
        blobs.append(blob)
        offset += len(blob)
    with args.output.open("xb") as out:
        out.write(head + b"\0" * (-len(head) % alignment))
        for blob in blobs:
            out.write(blob)
    print(f"{args.output}: {len(kept)} of {tensor_count} tensors, {args.output.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

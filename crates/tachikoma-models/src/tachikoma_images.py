"""Request-scoped image decoding limits for both model processors."""

import io
import math
import struct
import zlib

import numpy as np
import torch
from PIL import Image, ImageOps, WebPImagePlugin
from tachikoma_runtime import InvalidInput
from torchvision.io import decode_png


def _png_transparency(image, raw):
    """Match grayscale and truecolor keys before discarding source precision."""
    depth = raw[24]  # IHDR bit depth
    key = image.info.get("transparency")
    if key is None:
        return image
    if image.mode == "L" and depth in (2, 4):
        # Pillow expands the raster to 8 bits but keeps tRNS in source units.
        image.info["transparency"] = key * 255 // ((1 << depth) - 1)
    if image.mode != "RGB" or depth != 16:
        return image
    # Pillow drops the low byte of RGB16 samples. Decode the checked PNG at
    # full precision so an opaque neighbor with the same high bytes survives.
    try:
        samples = decode_png(torch.frombuffer(raw, dtype=torch.uint8))
    except RuntimeError as error:
        raise InvalidInput("Invalid 16-bit PNG raster") from error
    if samples.dtype != torch.uint16 or samples.shape != (3, image.height, image.width):
        raise InvalidInput("Inconsistent 16-bit PNG raster")
    pixels = samples.permute(1, 2, 0).numpy()
    transparent = np.all(pixels == np.asarray(key, dtype=np.uint16), axis=2)
    rgb = np.asarray(image).copy()
    rgb[transparent] = 255
    result = Image.fromarray(rgb)
    result.info.update(image.info)
    result.info.pop("transparency")
    return result


class ImageBudget:
    """Limit aggregate pixels and PNG metadata without mutating Pillow globals."""

    def __init__(self, pixels=16_000_000, metadata=1024 * 1024):
        self.pixels = pixels
        self.metadata = metadata

    def _charge(self, size):
        self.metadata -= size
        if self.metadata < 0:
            raise InvalidInput("PNG metadata budget exceeded")

    def _metadata(self, kind, payload):
        """Bound inflation before retaining any orientation-bearing text."""
        if kind == b"tEXt":
            return payload
        if kind == b"iTXt":
            if len(payload) < 2 or payload[:2] not in (b"\0\0", b"\1\0"):
                raise InvalidInput("Invalid PNG text flags")
            _, _, compressed = payload[2:].split(b"\0", 2)
            if not payload[0]:
                return compressed
        else:
            if not payload.startswith(b"\0"):
                raise InvalidInput("Invalid PNG compression method")
            compressed = payload[1:]
        stream = zlib.decompressobj()
        decoded = stream.decompress(compressed, self.metadata + 1)
        self._charge(len(decoded))
        if not stream.eof or stream.unused_data:
            raise InvalidInput("Invalid compressed PNG metadata")
        return decoded

    def _png(self, raw):
        """Check all chunks, including those after IDAT, before Pillow parses them."""
        if not raw.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"):
            raise InvalidInput("Invalid PNG signature")
        result = bytearray(raw[:8])
        profiles = {}
        view = memoryview(raw)
        pos = 8
        while pos + 12 <= len(raw):
            length, kind = struct.unpack_from(">I4s", raw, pos)
            end = pos + length + 12
            if end > len(raw) or zlib.crc32(view[pos + 4 : end - 4]) != int.from_bytes(
                raw[end - 4 : end], "big"
            ):
                raise InvalidInput("Invalid PNG chunk")
            if kind[0] & 32:  # PNG ancillary bit
                self._charge(length + 12)
            if kind in (b"tEXt", b"zTXt", b"iTXt", b"iCCP"):
                name, payload = raw[pos + 8 : end - 4].split(b"\0", 1)
                decoded = self._metadata(kind, payload)
                if kind != b"iCCP" and name in (
                    b"Raw profile type exif",
                    b"XML:com.adobe.xmp",
                ):
                    profiles[name.decode("ascii")] = decoded.decode("latin-1")
            else:
                result.extend(view[pos:end])
            if kind == b"IEND":
                if length or end != len(raw):
                    raise InvalidInput("Invalid PNG trailer")
                return result, profiles
            pos = end
        raise InvalidInput("Truncated PNG")

    def _webp_size(self, raw):
        # The pinned Pillow decoder allocates a canvas inside Image.open.
        size = WebPImagePlugin._get_size(raw[:30])
        if (
            WebPImagePlugin._accept(raw[:30]) is not True
            or not size
            or min(size) < 1
            or math.prod(size) > self.pixels
            or (raw[12:16] == b"VP8X" and raw[20] & 2)
        ):
            raise InvalidInput("Invalid or excessive WebP canvas")
        return size

    def decode(self, mime, raw):
        """Validate dimensions before rasterization. Retain only oriented RGB pixels."""
        fmt = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}[mime]
        size = self._webp_size(raw) if fmt == "WEBP" else None
        try:
            if fmt == "PNG":
                raw, profiles = self._png(raw)
            with Image.open(io.BytesIO(raw), formats=[fmt]) as image:
                if size and image.size != size:
                    raise InvalidInput("Inconsistent WebP canvas")
                pixels = image.width * image.height
                if pixels > self.pixels or getattr(image, "is_animated", False):
                    raise InvalidInput("Excessive pixels or animated image")
                self.pixels -= pixels
                if fmt == "PNG":
                    image.load()
                    image.info.update(profiles)
                    image = _png_transparency(image, raw)
                ImageOps.exif_transpose(image, in_place=True)
                if image.width * image.height != pixels:
                    raise InvalidInput("Inconsistent oriented image size")
                if fmt == "PNG" and image.mode == "I;16":
                    # Pillow's direct RGB conversion clips every value above 255.
                    samples = np.asarray(image)
                    gray = ((samples.astype(np.uint32) + 128) // 257).astype(np.uint8)
                    if "transparency" in image.info:
                        gray[samples == image.info["transparency"]] = 255
                    rgb = Image.fromarray(gray).convert("RGB")
                elif image.has_transparency_data:
                    rgba = image.convert("RGBA")
                    rgb = Image.new("RGB", image.size, "white")
                    rgb.paste(rgba, mask=rgba)
                else:
                    rgb = image.convert("RGB")
                rgb.info.clear()
                return rgb
        except InvalidInput:
            raise
        # Pillow may signal damaged ancillary chunks only during load().
        except (
            OSError,
            SyntaxError,
            ValueError,
            IndexError,
            struct.error,
            zlib.error,
            Image.DecompressionBombError,
        ) as error:
            raise InvalidInput("Invalid image data or MIME mismatch") from error

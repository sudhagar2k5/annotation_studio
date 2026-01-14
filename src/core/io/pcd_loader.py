"""PCD (Point Cloud Data) file loader."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import struct


class PCDLoader:
    """Loader for PCD (Point Cloud Data) files."""

    @staticmethod
    def load(file_path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """Load a PCD file.

        Args:
            file_path: Path to the PCD file

        Returns:
            points: (N, 3) array of XYZ coordinates
            colors: (N, 3) array of RGB colors (0-1 range) or None if not available
            metadata: Dictionary with PCD header information
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PCD file not found: {file_path}")

        with open(file_path, 'rb') as f:
            # Parse header
            header = {}
            while True:
                line = f.readline().decode('utf-8').strip()
                if line.startswith('DATA'):
                    header['DATA'] = line.split()[1]
                    break
                elif line.startswith('#'):
                    continue
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        header[parts[0]] = parts[1:]

            # Parse header fields
            fields = header.get('FIELDS', ['x', 'y', 'z'])
            sizes = [int(s) for s in header.get('SIZE', ['4', '4', '4'])]
            types = header.get('TYPE', ['F', 'F', 'F'])
            counts = [int(c) for c in header.get('COUNT', ['1'] * len(fields))]
            width = int(header.get('WIDTH', ['0'])[0])
            height = int(header.get('HEIGHT', ['1'])[0])
            points_count = int(header.get('POINTS', [str(width * height)])[0])
            data_format = header['DATA']

            # Build field info
            field_info = []
            offset = 0
            for i, field in enumerate(fields):
                size = sizes[i] if i < len(sizes) else 4
                dtype = types[i] if i < len(types) else 'F'
                count = counts[i] if i < len(counts) else 1
                field_info.append({
                    'name': field,
                    'size': size,
                    'type': dtype,
                    'count': count,
                    'offset': offset
                })
                offset += size * count

            point_size = offset

            # Read point data
            if data_format == 'ascii':
                points, colors = PCDLoader._read_ascii(f, fields, points_count)
            elif data_format == 'binary':
                points, colors = PCDLoader._read_binary(
                    f, field_info, point_size, points_count
                )
            elif data_format == 'binary_compressed':
                points, colors = PCDLoader._read_binary_compressed(
                    f, field_info, point_size, points_count
                )
            else:
                raise ValueError(f"Unsupported PCD data format: {data_format}")

            metadata = {
                'fields': fields,
                'width': width,
                'height': height,
                'points_count': points_count,
                'data_format': data_format
            }

            return points, colors, metadata

    @staticmethod
    def _read_ascii(f, fields: list, points_count: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Read ASCII format PCD data."""
        data = []
        for line in f:
            values = line.decode('utf-8').strip().split()
            if values:
                data.append([float(v) for v in values])

        if not data:
            return np.zeros((0, 3)), None

        data = np.array(data)

        # Extract XYZ
        xyz_indices = []
        for i, field in enumerate(fields):
            if field.lower() in ['x', 'y', 'z']:
                xyz_indices.append(i)

        if len(xyz_indices) >= 3:
            points = data[:, xyz_indices[:3]]
        else:
            points = data[:, :3] if data.shape[1] >= 3 else np.zeros((len(data), 3))

        # Extract RGB if available
        colors = None
        if 'rgb' in [f.lower() for f in fields]:
            rgb_idx = [f.lower() for f in fields].index('rgb')
            rgb_packed = data[:, rgb_idx].astype(np.uint32)
            colors = PCDLoader._unpack_rgb(rgb_packed)

        return points, colors

    @staticmethod
    def _read_binary(f, field_info: list, point_size: int,
                     points_count: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Read binary format PCD data."""
        raw_data = f.read(point_size * points_count)

        if len(raw_data) < point_size * points_count:
            points_count = len(raw_data) // point_size

        points = np.zeros((points_count, 3), dtype=np.float32)
        colors = None

        # Map type codes to numpy dtypes
        type_map = {
            ('F', 4): np.float32,
            ('F', 8): np.float64,
            ('U', 1): np.uint8,
            ('U', 2): np.uint16,
            ('U', 4): np.uint32,
            ('I', 1): np.int8,
            ('I', 2): np.int16,
            ('I', 4): np.int32,
        }

        # Extract fields
        for info in field_info:
            name = info['name'].lower()
            offset = info['offset']
            size = info['size']
            dtype_key = (info['type'], size)
            dtype = type_map.get(dtype_key, np.float32)

            values = np.frombuffer(
                raw_data, dtype=dtype,
                count=points_count,
                offset=0
            )

            # Handle stride
            if point_size != size:
                indices = np.arange(points_count) * (point_size // size) + (offset // size)
                full_data = np.frombuffer(raw_data, dtype=dtype)
                if indices[-1] < len(full_data):
                    values = full_data[indices]

            if name == 'x' and len(values) == points_count:
                points[:, 0] = values
            elif name == 'y' and len(values) == points_count:
                points[:, 1] = values
            elif name == 'z' and len(values) == points_count:
                points[:, 2] = values
            elif name == 'rgb' and len(values) == points_count:
                colors = PCDLoader._unpack_rgb(values.view(np.uint32))

        return points, colors

    @staticmethod
    def _read_binary_compressed(f, field_info: list, point_size: int,
                                points_count: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Read binary compressed format PCD data."""
        try:
            import lzf
        except ImportError:
            raise ImportError(
                "lzf library required for compressed PCD files. "
                "Install with: pip install python-lzf"
            )

        # Read compressed size and uncompressed size
        compressed_size = struct.unpack('I', f.read(4))[0]
        uncompressed_size = struct.unpack('I', f.read(4))[0]

        # Read and decompress
        compressed_data = f.read(compressed_size)
        raw_data = lzf.decompress(compressed_data, uncompressed_size)

        # Now parse as binary
        return PCDLoader._parse_binary_data(raw_data, field_info, point_size, points_count)

    @staticmethod
    def _parse_binary_data(raw_data: bytes, field_info: list, point_size: int,
                           points_count: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Parse binary point cloud data."""
        points = np.zeros((points_count, 3), dtype=np.float32)
        colors = None

        # Simple extraction for common case
        if len(raw_data) >= points_count * 12:  # At least XYZ as floats
            all_data = np.frombuffer(raw_data, dtype=np.float32)
            stride = point_size // 4

            if stride >= 3:
                points[:, 0] = all_data[0::stride][:points_count]
                points[:, 1] = all_data[1::stride][:points_count]
                points[:, 2] = all_data[2::stride][:points_count]

        return points, colors

    @staticmethod
    def _unpack_rgb(rgb_packed: np.ndarray) -> np.ndarray:
        """Unpack RGB values from packed 32-bit integers."""
        r = ((rgb_packed >> 16) & 0xFF).astype(np.float32) / 255.0
        g = ((rgb_packed >> 8) & 0xFF).astype(np.float32) / 255.0
        b = (rgb_packed & 0xFF).astype(np.float32) / 255.0
        return np.column_stack([r, g, b])

    @staticmethod
    def save(file_path: str, points: np.ndarray,
             colors: Optional[np.ndarray] = None,
             binary: bool = True) -> None:
        """Save points to a PCD file.

        Args:
            file_path: Output file path
            points: (N, 3) array of XYZ coordinates
            colors: Optional (N, 3) array of RGB colors (0-1 range)
            binary: If True, save in binary format; otherwise ASCII
        """
        file_path = Path(file_path)
        n_points = len(points)

        # Build header
        header_lines = [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
        ]

        if colors is not None:
            header_lines.extend([
                "FIELDS x y z rgb",
                "SIZE 4 4 4 4",
                "TYPE F F F U",
                "COUNT 1 1 1 1",
            ])
        else:
            header_lines.extend([
                "FIELDS x y z",
                "SIZE 4 4 4",
                "TYPE F F F",
                "COUNT 1 1 1",
            ])

        header_lines.extend([
            f"WIDTH {n_points}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {n_points}",
            f"DATA {'binary' if binary else 'ascii'}"
        ])

        header = '\n'.join(header_lines) + '\n'

        with open(file_path, 'wb') as f:
            f.write(header.encode('utf-8'))

            if binary:
                if colors is not None:
                    # Pack RGB
                    rgb_packed = (
                        (colors[:, 0] * 255).astype(np.uint32) << 16 |
                        (colors[:, 1] * 255).astype(np.uint32) << 8 |
                        (colors[:, 2] * 255).astype(np.uint32)
                    )
                    data = np.column_stack([
                        points.astype(np.float32),
                        rgb_packed.view(np.float32)
                    ])
                else:
                    data = points.astype(np.float32)
                f.write(data.tobytes())
            else:
                for i in range(n_points):
                    if colors is not None:
                        rgb = int(colors[i, 0] * 255) << 16 | \
                              int(colors[i, 1] * 255) << 8 | \
                              int(colors[i, 2] * 255)
                        line = f"{points[i, 0]} {points[i, 1]} {points[i, 2]} {rgb}\n"
                    else:
                        line = f"{points[i, 0]} {points[i, 1]} {points[i, 2]}\n"
                    f.write(line.encode('utf-8'))


def load_pcd(file_path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Convenience function to load a PCD file.

    Returns:
        points: (N, 3) array of XYZ coordinates
        colors: (N, 3) array of RGB colors or None
        metadata: Dictionary with header information
    """
    return PCDLoader.load(file_path)


def save_pcd(file_path: str, points: np.ndarray,
             colors: Optional[np.ndarray] = None, binary: bool = True) -> None:
    """Convenience function to save a PCD file."""
    PCDLoader.save(file_path, points, colors, binary)

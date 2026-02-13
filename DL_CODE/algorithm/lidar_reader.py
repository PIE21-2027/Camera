"""
LiDAR Reader Wrapper for DL_CODE
Imports RPLidarReader from CODE directory for compatibility
"""

import sys
import os

# Add CODE directory to path to import the actual implementation
code_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'CODE')
code_dir = os.path.abspath(code_dir)

if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

# Import the actual RPLidarReader from CODE/interface_lidar.py
try:
    from interface_lidar import RPLidarReader
    print(f"✓ RPLidarReader imported from CODE/interface_lidar.py")
except ImportError as e:
    print(f"✗ Failed to import RPLidarReader from CODE directory: {e}")
    print(f"  Searched in: {code_dir}")
    raise

# Re-export for convenience
__all__ = ['RPLidarReader']

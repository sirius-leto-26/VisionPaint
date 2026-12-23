from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CameraDevice:
    index: int
    name: str
    device_path: str
    location_id: str

    @property
    def identity(self) -> str:
        return self.location_id or self.device_path or f"{self.name}::{self.index}"


def discover_cameras() -> list[CameraDevice]:
    from comgrab3 import enumerate_cameras

    cameras = enumerate_cameras()
    devices = []
    for camera in cameras:
        device_path = str(camera.get("device_path") or "")
        location_id = str(camera.get("location_id") or "")
        if location_id.casefold() in {"n/a", "none", "null"}:
            location_id = ""
        index = int(camera["index"])
        devices.append(
            CameraDevice(
                index=index,
                name=str(camera.get("name") or f"Видеоустройство {index + 1}"),
                device_path=device_path,
                location_id=location_id,
            )
        )
    return sorted(devices, key=lambda device: (device.name.casefold(), device.identity))

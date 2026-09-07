#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo ./install.sh" >&2
  exit 1
fi

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR=/opt/microscope-camera
DATA_DIR=/var/lib/microscope-camera
SERVICE_USER=microscope-camera

apt-get update
apt-get install -y --no-install-recommends python3-venv python3-picamera2 python3-pil avahi-daemon
id "$SERVICE_USER" >/dev/null 2>&1 || useradd --system --home-dir "$APP_DIR" --shell /usr/sbin/nologin --groups video,render "$SERVICE_USER"
usermod -a -G video,render "$SERVICE_USER"
install -d -o "$SERVICE_USER" -g "$SERVICE_USER" "$APP_DIR" "$DATA_DIR/photos" "$DATA_DIR/videos"
cp -a "$SOURCE_DIR/microscope_camera" "$SOURCE_DIR/requirements.txt" "$APP_DIR/"
python3 -m venv --system-site-packages "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements.txt"
chown -R "$SERVICE_USER:$SERVICE_USER" "$APP_DIR" /var/lib/microscope-camera
install -m 0644 "$SOURCE_DIR/systemd/microscope-camera.service" /etc/systemd/system/microscope-camera.service
cat >/etc/default/microscope-camera <<'EOF'
MICROSCOPE_PHOTO_DIR=/var/lib/microscope-camera/photos
MICROSCOPE_VIDEO_DIR=/var/lib/microscope-camera/videos
MICROSCOPE_MIN_VIDEO_FREE_BYTES=268435456
MICROSCOPE_ALLOW_SHUTDOWN=1
EOF
cat >/etc/sudoers.d/microscope-camera <<'EOF'
microscope-camera ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff
EOF
chmod 0440 /etc/sudoers.d/microscope-camera
visudo -cf /etc/sudoers.d/microscope-camera
systemctl daemon-reload
systemctl enable --now microscope-camera.service
echo "Installed. Open http://microscopepi.local:8080"

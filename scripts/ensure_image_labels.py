import os
import shutil
from difflib import get_close_matches

CANONICAL = ['angry','happy','sad','surprised','fear','disgust','neutral']
BASE_DIRS = [os.path.join('data','image','matched'), os.path.join('data','image','train'), os.path.join('data','image','test')]
REPORT = os.path.join('features','label_migration_report.txt')

def list_subdirs(path):
    try:
        return [d for d in os.listdir(path) if os.path.isdir(os.path.join(path,d))]
    except Exception:
        return []

def ensure_dirs():
    for base in BASE_DIRS:
        os.makedirs(base, exist_ok=True)
        for lab in CANONICAL:
            os.makedirs(os.path.join(base, lab), exist_ok=True)

def suggest_and_move(apply=False):
    report_lines = []
    for base in BASE_DIRS:
        subs = list_subdirs(base)
        # ignore canonical which already created
        subs = [s for s in subs if s not in CANONICAL]
        report_lines.append(f'Base: {base} — found {len(subs)} non-canonical subdirs')
        for s in subs:
            # find best match
            matches = get_close_matches(s.lower(), CANONICAL, n=1, cutoff=0.6)
            target = matches[0] if matches else None
            report_lines.append(f'  {s} -> {target}')
            if apply and target:
                src_dir = os.path.join(base, s)
                dst_dir = os.path.join(base, target)
                moved = 0
                for fname in os.listdir(src_dir):
                    if not fname.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                        continue
                    src = os.path.join(src_dir, fname)
                    dst = os.path.join(dst_dir, fname)
                    # avoid overwrite: if exists, add suffix
                    if os.path.exists(dst):
                        name, ext = os.path.splitext(fname)
                        i = 1
                        while True:
                            newname = f"{name}_{i}{ext}"
                            newdst = os.path.join(dst_dir, newname)
                            if not os.path.exists(newdst):
                                dst = newdst
                                break
                            i += 1
                    try:
                        shutil.move(src, dst)
                        moved += 1
                    except Exception as e:
                        report_lines.append(f'    FAILED move {src} -> {dst}: {e}')
                report_lines.append(f'    moved {moved} files from {s} -> {target}')
                # optionally remove empty src_dir
                try:
                    if not os.listdir(src_dir):
                        os.rmdir(src_dir)
                        report_lines.append(f'    removed empty dir {src_dir}')
                except Exception:
                    pass

    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    return report_lines

if __name__ == '__main__':
    print('Ensuring canonical label directories...')
    ensure_dirs()
    print('Scanning existing folders and suggesting mappings...')
    reps = suggest_and_move(apply=True)
    print('\n'.join(reps[:50]))
    print('\nFull report written to', REPORT)

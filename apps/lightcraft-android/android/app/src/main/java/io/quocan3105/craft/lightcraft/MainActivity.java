package io.quocan3105.craft.lightcraft;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.OpenableColumns;
import android.view.Display;
import android.view.View;
import android.view.WindowManager;

import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;

import com.google.androidgamesdk.GameActivity;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends GameActivity {
    private static final int REQ_OPEN_DOCUMENT = 9101;

    static {
        System.loadLibrary("lightcraft_android");
    }

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final ExecutorService ioPool = Executors.newSingleThreadExecutor();
    private boolean polling = false;

    private final Runnable pollPickTrigger = new Runnable() {
        @Override
        public void run() {
            if (!polling) return;
            File root = getFilesDir();
            if (root != null) {
                File flag = new File(root, ".pick_open");
                if (flag.exists() && flag.delete()) {
                    launchSafPicker();
                }
            }
            handler.postDelayed(this, 200);
        }
    };

    private void enableHighestRefreshRate() {
        try {
            Display display = getDisplay();
            if (display == null) return;
            Display.Mode current = display.getMode();
            Display.Mode best = current;
            for (Display.Mode m : display.getSupportedModes()) {
                if (m.getPhysicalWidth() == current.getPhysicalWidth()
                        && m.getPhysicalHeight() == current.getPhysicalHeight()
                        && m.getRefreshRate() > best.getRefreshRate()) {
                    best = m;
                }
            }
            if (best.getModeId() != current.getModeId()) {
                WindowManager.LayoutParams lp = getWindow().getAttributes();
                lp.preferredDisplayModeId = best.getModeId();
                getWindow().setAttributes(lp);
            }
        } catch (Throwable ignored) {}
    }

    private void applyTabletChrome() {
        getWindow().getAttributes().layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        if (isInMultiWindowMode()) {
            // Keep Samsung DeX / split-screen window bar clean
            WindowCompat.setDecorFitsSystemWindows(getWindow(), true);
            return;
        }
        WindowCompat.setDecorFitsSystemWindows(getWindow(), false);
        View decor = getWindow().getDecorView();
        WindowInsetsControllerCompat ctrl = new WindowInsetsControllerCompat(getWindow(), decor);
        ctrl.hide(WindowInsetsCompat.Type.systemBars());
        ctrl.setSystemBarsBehavior(WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
    }

    private void launchSafPicker() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(intent, REQ_OPEN_DOCUMENT);
    }

    private void handleIncomingIntent(Intent intent) {
        if (intent == null) return;
        String action = intent.getAction();
        if (Intent.ACTION_VIEW.equals(action) && intent.getData() != null) {
            copyUriToInbox(intent.getData());
        } else if (Intent.ACTION_SEND.equals(action)) {
            Uri uri = intent.getParcelableExtra(Intent.EXTRA_STREAM);
            if (uri != null) copyUriToInbox(uri);
        } else if (Intent.ACTION_SEND_MULTIPLE.equals(action)) {
            java.util.ArrayList<Uri> uris = intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM);
            if (uris != null) {
                for (Uri u : uris) {
                    if (u != null) copyUriToInbox(u);
                }
            }
        }
    }

    private String queryDisplayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String n = c.getString(0);
                if (n != null && !n.trim().isEmpty()) return n.replace('/', '_').replace('\\', '_');
            }
        } catch (Throwable ignored) {}
        String last = uri.getLastPathSegment();
        if (last != null && !last.trim().isEmpty()) {
            int idx = last.lastIndexOf('/');
            return (idx >= 0 ? last.substring(idx + 1) : last).replace(':', '_');
        }
        return "import_" + System.currentTimeMillis() + ".bin";
    }

    private void copyUriToInbox(final Uri uri) {
        ioPool.execute(() -> {
            File root = getFilesDir();
            if (root == null) root = getExternalFilesDir(null);
            if (root == null) return;
            File inbox = new File(root, "Inbox");
            if (!inbox.exists()) inbox.mkdirs();
            String name = queryDisplayName(uri);
            File tmp = new File(inbox, "." + name + ".tmp");
            File dst = new File(inbox, name);
            try (InputStream in = getContentResolver().openInputStream(uri);
                 FileOutputStream out = new FileOutputStream(tmp)) {
                if (in == null) return;
                byte[] buf = new byte[131072];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                out.flush();
                tmp.renameTo(dst);
            } catch (Throwable ignored) {
                tmp.delete();
            }
        });
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        applyTabletChrome();
        super.onCreate(savedInstanceState);
        enableHighestRefreshRate();
        handleIncomingIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        handleIncomingIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        applyTabletChrome();
        enableHighestRefreshRate();
        polling = true;
        handler.postDelayed(pollPickTrigger, 200);
    }

    @Override
    protected void onPause() {
        polling = false;
        handler.removeCallbacks(pollPickTrigger);
        super.onPause();
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level >= TRIM_MEMORY_RUNNING_LOW) {
            ioPool.execute(() -> {
                File root = getFilesDir();
                if (root != null) {
                    try (FileOutputStream out = new FileOutputStream(new File(root, ".trim_mem"))) {
                        out.write(String.valueOf(level).getBytes());
                    } catch (Throwable ignored) {}
                }
            });
        }
    }

    @Override
    @SuppressWarnings("deprecation")
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_OPEN_DOCUMENT && resultCode == Activity.RESULT_OK && data != null) {
            ClipData clip = data.getClipData();
            if (clip != null) {
                for (int i = 0; i < clip.getItemCount(); i++) {
                    Uri u = clip.getItemAt(i).getUri();
                    if (u != null) copyUriToInbox(u);
                }
            } else if (data.getData() != null) {
                copyUriToInbox(data.getData());
            }
        }
    }
}

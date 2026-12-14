"""
chrome_autoversion.py
=====================
Stačí jednou naimportovat (na začátku agent_core.py). Každé volání
uc.Chrome(...) pak automaticky dostane version_main = hlavní verze
Chromu nainstalovaného v tomto počítači. Po auto-updatu Chromu
se nemusí nic upravovat.

Explicitně zadané version_main (např. v livesport_odds_scraper.py) se nepřepisuje.
"""
import winreg

import undetected_chromedriver as uc


def installed_chrome_major():
    """Hlavní verze nainstalovaného Chromu z registrů Windows, jinak None."""
    for hive, path in (
        (winreg.HKEY_CURRENT_USER, r"Software\Google\Chrome\BLBeacon"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Google\Chrome\BLBeacon"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Google\Chrome\BLBeacon"),
    ):
        try:
            with winreg.OpenKey(hive, path) as key:
                return int(winreg.QueryValueEx(key, "version")[0].split(".")[0])
        except OSError:
            continue
    return None


if not getattr(uc.Chrome, "_autoversion_patched", False):
    _orig_init = uc.Chrome.__init__

    def _init_with_version(self, *args, **kwargs):
        if kwargs.get("version_main") is None:
            kwargs["version_main"] = installed_chrome_major()
        _orig_init(self, *args, **kwargs)

    uc.Chrome.__init__ = _init_with_version
    uc.Chrome._autoversion_patched = True
    print(f"  🔧 Chrome auto-verze: {installed_chrome_major()}")
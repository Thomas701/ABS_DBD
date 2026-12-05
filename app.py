"""PerfectQTE launcher: pick the screen to watch and the settings, then start the overlay.

    python app.py        (or double-click "Lancer PerfectQTE.bat")
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import mss
from PIL import Image, ImageTk

from qte_actions import KeyActions
from qte_screenshots import check_folder, default_folder, remember_folder

_MSS = getattr(mss, "MSS", None) or mss.mss
THUMB_W = 260


def captured_key(event):
    """Convert a Tk key press to a name understood by the keyboard backend."""
    if event.char and event.char.isprintable() and not event.char.isspace():
        return event.char.lower()
    symbol = event.keysym.removeprefix("KP_")
    aliases = {
        "Return": "enter", "Enter": "enter", "ISO_Left_Tab": "tab",
        "Shift_L": "left shift", "Shift_R": "right shift",
        "Control_L": "left ctrl", "Control_R": "right ctrl",
        "Alt_L": "left alt", "Alt_R": "alt gr",
        "Win_L": "left windows", "Win_R": "right windows",
        "Super_L": "left windows", "Super_R": "right windows",
        "Prior": "page up", "Next": "page down", "Caps_Lock": "caps lock",
        "Num_Lock": "num lock", "Scroll_Lock": "scroll lock", "Print": "print screen",
        "Add": "+", "Subtract": "-", "Multiply": "*", "Divide": "/",
        "Decimal": ".", "Separator": ",",
        "dead_circumflex": "^", "dead_diaeresis": "¨", "dead_acute": "´",
        "dead_grave": "`", "dead_tilde": "~",
    }
    return aliases.get(symbol, symbol.lower())


def round_delay(value):
    """Slider position -> response delay in ms, by steps of 10 ms."""
    return int(round(float(value) / 10.0)) * 10


def screen_thumbnails():
    """[(monitor index, monitor dict, PIL thumbnail)] for every physical screen."""
    out = []
    with _MSS() as sct:
        for i, m in enumerate(sct.monitors[1:], start=1):
            shot = sct.grab(m)
            img = Image.frombytes("RGB", shot.size, shot.rgb)
            img.thumbnail((THUMB_W, THUMB_W))
            out.append((i, m, img))
    return out


def ask_settings(parent=None, worker=None):
    """Show the launcher, or a nonmodal settings window for an existing worker."""
    screens = screen_thumbnails()
    root = tk.Toplevel(parent) if parent is not None else tk.Tk()
    root.title("PerfectQTE — Réglages" if worker else "PerfectQTE")
    root.resizable(False, False)
    pad = {"padx": 10, "pady": 6}
    result = {}
    initial = dict(monitor=next((i for i, m, _ in screens if m.get("is_primary")), 1),
                   seuil=0.80, preview=False, cooldown_ms=500, good_percent=100, good_delay_ms=0,
                   keys={"good": "", "standard": "", "bad": ""},
                   screenshot_on=[], screenshot_dir=str(default_folder()))
    if worker:
        args = worker.args
        initial.update(monitor=args.monitor, seuil=args.seuil, preview=args.preview,
                       cooldown_ms=args.cooldown_ms, good_percent=args.good_percent,
                       good_delay_ms=args.good_delay_ms,
                       screenshot_on=list(args.screenshot_on), screenshot_dir=args.screenshot_dir,
                       keys={name: getattr(args, f"key_{name}") for name in initial["keys"]})
    status = tk.StringVar(value="Chaque modification est prise en compte immédiatement." if worker else "")

    def apply_live(**settings):
        if worker:
            try:
                worker.configure(settings)
            except (ValueError, OSError) as exc:
                status.set(str(exc))
                return False
            status.set("Réglages appliqués. Appuis suspendus pendant l'édition ; retournez au jeu pour reprendre.")
        return True

    # ---- screen choice -----------------------------------------------------------
    monitor = tk.IntVar(value=initial["monitor"])
    photos = []                                      # keep references alive
    root.screen_photos = photos
    if len(screens) > 1:
        ttk.Label(root, text="Quel écran affiche le jeu ?",
                  font=("Segoe UI", 12, "bold")).grid(row=0, column=0, columnspan=len(screens), **pad)
        for col, (i, m, img) in enumerate(screens):
            photo = ImageTk.PhotoImage(img)
            photos.append(photo)
            name = f"Écran {i} — {m['width']}×{m['height']}" + ("  (principal)" if m.get("is_primary") else "")
            rb = tk.Radiobutton(root, image=photo, text=name, compound="top", variable=monitor, value=i,
                                indicatoron=False, selectcolor="#9fd3ff", bd=3, padx=6, pady=6,
                                font=("Segoe UI", 10), command=lambda: apply_live(monitor=monitor.get()))
            rb.grid(row=1, column=col, **pad)
    else:
        m = screens[0][1]
        ttk.Label(root, text=f"Écran unique détecté : {m['width']}×{m['height']}",
                  font=("Segoe UI", 11)).grid(row=0, column=0, **pad)
    span = max(1, len(screens))

    # ---- settings --------------------------------------------------------------------
    box = ttk.LabelFrame(root, text="Réglages")
    box.grid(row=2, column=0, columnspan=span, sticky="ew", padx=10, pady=8)

    seuil = tk.DoubleVar(value=initial["seuil"] * 100)
    seuil_txt = ttk.Label(box, text="", width=6)
    def change_seuil(value):
        seuil_txt.config(text=f"{float(value):.0f} %")
        apply_live(seuil=float(value) / 100.0)

    ttk.Label(box, text="Confiance minimale pour OUI / NEUTRE :").grid(row=0, column=0, sticky="w", **pad)
    root.seuil_scale = ttk.Scale(box, from_=34, to=99, variable=seuil, length=220, command=change_seuil)
    root.seuil_scale.grid(row=0, column=1, **pad)
    seuil_txt.grid(row=0, column=2, **pad)
    seuil_txt.config(text=f"{initial['seuil']:.0%}")

    keys = {}

    def assign_key(verdict, key):
        values = {name: variable.get() for name, variable in keys.items()}
        values[verdict] = key
        try:
            KeyActions(values)
        except ValueError as exc:
            status.set(str(exc))
            root.bell()
            return
        if apply_live(keys=values):
            keys[verdict].set(key)

    def capture(event, verdict):
        assign_key(verdict, captured_key(event))
        return "break"  # Do not type text, move focus with Tab or start the tool with Enter.

    for row, (verdict, label) in enumerate((
        ("good", "Touche 1 — OUI / good :"),
        ("standard", "Touche 2 — NEUTRE / standard :"),
        ("bad", "Touche 3 — NON / bad :"),
    ), start=1):
        keys[verdict] = tk.StringVar(value=initial["keys"][verdict])
        ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", **pad)
        entry = ttk.Entry(box, textvariable=keys[verdict], width=22, state="readonly")
        entry.grid(row=row, column=1, **pad)
        entry.bind("<KeyPress>", lambda event, name=verdict: capture(event, name))
        ttk.Button(box, text="×", width=3, takefocus=False,
                   command=lambda name=verdict: assign_key(name, "")).grid(row=row, column=2, **pad)

    cooldown = tk.StringVar(value=str(initial["cooldown_ms"]))
    ttk.Label(box, text="Délai minimal entre deux appuis (ms) :").grid(
        row=4, column=0, sticky="w", **pad)
    ttk.Entry(box, textvariable=cooldown, width=22).grid(row=4, column=1, **pad)

    def change_cooldown(*_):
        text = cooldown.get().strip()
        if not text.isdigit():                       # incomplete or invalid: keep the running delay
            if worker:
                status.set("Délai invalide : entrer un nombre entier de millisecondes (délai actuel conservé).")
            return
        apply_live(cooldown_ms=int(text))
    cooldown.trace_add("write", change_cooldown)

    good_percent = tk.DoubleVar(value=initial["good_percent"])
    good_txt = ttk.Label(box, text=f"{initial['good_percent']} %", width=6)
    def change_preference(value):
        preference = round(float(value))
        good_txt.config(text=f"{preference} %")
        apply_live(good_percent=preference)
    ttk.Label(box, text="Préférence : 0 % standard → 100 % good").grid(
        row=5, column=0, sticky="w", **pad)
    ttk.Scale(box, from_=0, to=100, variable=good_percent, length=220,
              command=change_preference).grid(
                  row=5, column=1, **pad)
    good_txt.grid(row=5, column=2, **pad)

    good_delay = tk.DoubleVar(value=initial["good_delay_ms"])
    delay_txt = ttk.Label(box, text=f"{initial['good_delay_ms']} ms", width=8)
    def change_good_delay(value):
        delay_ms = round_delay(value)
        delay_txt.config(text=f"{delay_ms} ms")
        apply_live(good_delay_ms=delay_ms)
    ttk.Label(box, text="Délai de réponse après un good (0 à 1 s) :").grid(
        row=6, column=0, sticky="w", **pad)
    ttk.Scale(box, from_=0, to=1000, variable=good_delay, length=220,
              command=change_good_delay).grid(row=6, column=1, **pad)
    delay_txt.grid(row=6, column=2, **pad)
    ttk.Label(box, text="Cliquez sur un champ, puis appuyez sur la touche à affecter. × pour supprimer.\n"
                        "Un champ vide désactive les appuis pour ce verdict.\n"
                        "0 % : ignorer good et attendre standard. 100 % : accepter chaque good.\n"
                        "Entre les deux : probabilité d'accepter chaque passage good.\n"
                        "Délai de réponse : attente entre la détection d'un good et l'appui sur Touche 1.",
              foreground="#666").grid(row=7, column=0, columnspan=3, sticky="w", **pad)

    preview = tk.BooleanVar(value=initial["preview"])
    ttk.Checkbutton(box, text="Afficher l'aperçu de la zone analysée", variable=preview,
                    command=lambda: apply_live(preview=preview.get())).grid(
        row=8, column=0, columnspan=3, sticky="w", **pad)

    # ---- screenshots -------------------------------------------------------------------
    shots = ttk.LabelFrame(root, text="Captures d'écran")
    shots.grid(row=3, column=0, columnspan=span, sticky="ew", padx=10, pady=8)
    ttk.Label(shots, text="Capturer l'écran quand le verdict devient :").grid(
        row=0, column=0, sticky="w", **pad)
    choices = ttk.Frame(shots)
    choices.grid(row=0, column=1, columnspan=2, sticky="w")
    shot_vars = {}
    for col, (verdict, label) in enumerate((("good", "OUI / good"), ("standard", "NEUTRE / standard"),
                                            ("bad", "NON / bad"))):
        shot_vars[verdict] = tk.BooleanVar(value=verdict in initial["screenshot_on"])
        ttk.Checkbutton(choices, text=label, variable=shot_vars[verdict],
                        command=lambda name=verdict: change_shots(name)).grid(
            row=0, column=col, sticky="w", padx=(0, 12))
    folder = tk.StringVar(value=initial["screenshot_dir"])
    ttk.Label(shots, text="Dossier (un sous-dossier par verdict) :").grid(row=1, column=0, sticky="w", **pad)
    folder_entry = ttk.Entry(shots, textvariable=folder, width=44)
    folder_entry.grid(row=1, column=1, sticky="ew", **pad)
    ttk.Button(shots, text="Parcourir…", command=lambda: browse_folder()).grid(row=1, column=2, **pad)

    def chosen_shots():
        return [verdict for verdict, variable in shot_vars.items() if variable.get()]

    def apply_shots(changed=None):
        """Applies boxes and folder; on refusal the box just ticked is unticked again."""
        try:
            path = check_folder(folder.get(), create=bool(chosen_shots()))
        except ValueError as exc:
            status.set(str(exc))
            if changed is not None:
                shot_vars[changed].set(False)
            return False
        if not apply_live(screenshot_on=chosen_shots(), screenshot_dir=str(path)):
            if changed is not None:
                shot_vars[changed].set(False)
            return False
        remember_folder(path)
        if not worker:
            status.set(f"Captures enregistrées dans {path}" if chosen_shots() else "")
        return True

    def change_shots(verdict):
        apply_shots(verdict if shot_vars[verdict].get() else None)

    def browse_folder():
        start = folder.get().strip() or str(default_folder())
        chosen = filedialog.askdirectory(parent=root, initialdir=start,
                                         title="Dossier des captures d'écran")
        if chosen:
            folder.set(str(Path(chosen)))
            apply_shots()

    folder_entry.bind("<Return>", lambda e: (apply_shots(), "break")[1])
    folder_entry.bind("<FocusOut>", lambda e: apply_shots())

    ttk.Label(root, foreground="#666",
              text="Fenêtre du verdict : glisser pour déplacer · +/- pour le seuil · Échap ou clic droit pour fermer"
              ).grid(row=4, column=0, columnspan=span, **pad)

    def go():
        try:
            delay = int(cooldown.get())
        except ValueError:
            messagebox.showerror("Réglages invalides", "Le délai doit être un nombre entier de millisecondes.",
                                 parent=root)
            return
        key_values = {verdict: value.get().strip() for verdict, value in keys.items()}
        preference = round(good_percent.get())
        response_delay = round_delay(good_delay.get())
        try:
            KeyActions(key_values, delay, preference, response_delay)
            shot_folder = check_folder(folder.get(), create=bool(chosen_shots()))
        except ValueError as exc:
            messagebox.showerror("Réglages invalides", str(exc), parent=root)
            return
        remember_folder(shot_folder)
        result.update(monitor=monitor.get(), seuil=seuil.get() / 100.0, preview=preview.get(),
                      keys=key_values, cooldown_ms=delay, good_percent=preference,
                      good_delay_ms=response_delay, screenshot_on=chosen_shots(),
                      screenshot_dir=str(shot_folder))
        root.destroy()

    if worker:                                       # everything applies live: only a way to close
        ttk.Button(root, text="Fermer", command=root.destroy).grid(
            row=5, column=0, columnspan=span, pady=(4, 12))
    else:
        ttk.Button(root, text="Démarrer", command=go).grid(
            row=5, column=0, columnspan=span, pady=(4, 12))
    ttk.Label(root, textvariable=status, wraplength=650).grid(
        row=6, column=0, columnspan=span, padx=10, pady=(0, 10))
    if worker:

        focus_job = None

        def update_pause():
            nonlocal focus_job
            focus_job = None
            try:
                focus = root.focus_displayof()
                editing = focus is not None and focus.winfo_toplevel() == root
            except KeyError:  # Tk's native message boxes are not registered Python widgets.
                editing = True
            try:
                worker.actions.set_paused(editing)
            except OSError as exc:
                status.set(str(exc))

        def on_focus(event):
            nonlocal focus_job
            if focus_job is not None:
                root.after_cancel(focus_job)
            focus_job = root.after_idle(update_pause)

        def on_destroy(event):
            if event.widget == root:
                if focus_job is not None:
                    root.after_cancel(focus_job)
                worker.actions.set_paused(False)

        root.bind("<FocusIn>", on_focus)
        root.bind("<FocusOut>", on_focus)
        root.bind("<Destroy>", on_destroy)
        worker.actions.set_paused(True)
    if not worker:
        root.bind("<Return>", lambda e: go() if e.widget is not folder_entry else None)
    # centre the window and bring it in front of the other windows
    root.update_idletasks()
    w, h = root.winfo_reqwidth(), root.winfo_reqheight()
    root.geometry(f"+{(root.winfo_screenwidth() - w) // 2}+{(root.winfo_screenheight() - h) // 2}")
    root.attributes("-topmost", worker is None)
    root.focus_force()
    if worker:
        return root
    root.mainloop()
    return result or None


def main():
    settings = ask_settings()
    if not settings:
        return
    print("Chargement du modele...")
    import live                                      # heavy import (torch) only once started
    args = live.build_parser().parse_args([])
    args.monitor = settings["monitor"]
    args.seuil = settings["seuil"]
    args.preview = settings["preview"]
    args.key_good = settings["keys"]["good"]
    args.key_standard = settings["keys"]["standard"]
    args.key_bad = settings["keys"]["bad"]
    args.cooldown_ms = settings["cooldown_ms"]
    args.good_percent = settings["good_percent"]
    args.good_delay_ms = settings["good_delay_ms"]
    args.screenshot_on = settings["screenshot_on"]
    args.screenshot_dir = settings["screenshot_dir"]
    live.start(args)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:                            # PerfectQTE.exe --list / --benchmark ... = live.py
        import live
        live.main()
    else:
        main()

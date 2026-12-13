# Warm keyboard reopening · 2026-12-13 UTC

On the unfolded Razr 60 Ultra, six hide/show cycles preserved the synthetic
field contents, cursor and focus at the sampled checks. Time from show request
to a frame callback observing a visible IME with positive bottom inset was
91.956–107.855 ms, median 106.495 ms. On each cycle the probe first waited for
a hidden keyboard with zero bottom inset. Frame sampling includes scheduling
delay. This differs from the earlier fresh editor focus-to-inset measurement.

The same editor and keyboard processes stayed warm. Neither word commits nor
suggestions were exercised. This is insufficient to establish inference
cancellation, recovery after service death or continued typing.

## Capture and replay

The separate diagnostic editor used Probe.java here with the [existing probe
manifest](../unfolded/diag/editor/AndroidManifest.xml) and identical local
build procedure. Its APK SHA-256 was
`7591593961b21c9205be72b3886c6f377ec8f9e76eff023269369868908c1e50`.
The editor supplied the fixed synthetic value itself. No keys were injected.

For display 0 the host verified OPENED posture, unlocked screen, thermal status
0 and the same default Monolith process at preflight and after the cycles.
The host started the probe activity, waited 14 seconds and retained only the
IME state flags and probe status line from the input method and activity
dumps. After the run the host checked the probe hash, uninstalled it and
confirmed its absence. The default keyboard and original APK digest matched
the [baseline](../razr/). These device checks are capture notes.

Run `sha256sum -c SHA256SUMS && python3 -B -m unittest -v test_reopen` here
to verify retained files, validate both IME and editor state and recompute
the timing summary offline. The offline checks do not contact a device.

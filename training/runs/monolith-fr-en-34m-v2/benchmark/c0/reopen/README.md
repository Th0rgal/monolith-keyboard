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

## Folded Razr · display 1 · 2026-12-14 UTC

**The original positive-inset test remains incomplete.** The first attempt
(`outer/incomplete.txt`) retained the field but never saw a qualifying inset.
Another attempt lacked an editor response (`outer/no-editor.txt`). A launch
trace and a subsequent wait reached Motorola’s external-display approval
activity without a usable sample. On retry the original editor launched
(`outer/inset.txt`). The IME reported input shown and window visible, but
the editor timed out with zero completed cycles. Window Manager showed a
visible IME source from (0,923) to (1080,923), a zero-height rectangle.

A separate [probe](outer/Probe.java) using the same manifest and build procedure
recorded the first frame reporting WindowInsets.isVisible for the IME and
sampled the bottom inset independently. APK SHA-256 was
`66d1ad4e4b16cafd3475a7b1688ed31b3f64324dd40402c9d5ae59981447fd84`.
The host launched on display 1 with CLOSED_HALL posture and polled once per
second until completion. The editor measured elapsed nanoseconds internally.
All six hide/show cycles preserved the synthetic field, focus and selection at
sampled checks. In [the final observation](outer/flag.txt) the visibility flag
took 33.563–34.347 ms, median 33.846 ms. All six bottom insets were zero.
This cannot establish rendered keyboard height, usable keys or word timing.
Do not compare this median with the display 0 positive-inset median.

At the endpoints the keyboard PID was stable and thermal status was 0.
The temporary editor was removed, its absence verified, and Monolith remained
the default with the same APK hash. The text files contain filtered status
lines only. The offline checks reject every outer capture as a positive-inset
result and verify the separate flag statistic.

# Abgaben

[xmas26-submission.zip](xmas26-submission.zip) ist die erste manuelle Abgabe vom 11. Dezember 2026. Das Archiv hat den offiziellen Offline-Check bestanden. [Prüfsumme und Holdout-Ergebnisse](../docs/PLAN.md#geprüfte-abgabe)

[xmas26-submission-v2.zip](xmas26-submission-v2.zip) ist ein separat geprüfter Kandidat mit projizierten Flugbahnen. Auf dem bereits verwendeten 120-Fälle-Benchmark erreicht er 0,22380 Brier. Die erste Abgabe erreichte 0,22345. Der Kandidat wurde im Portal noch nicht eingereicht.

SHA-256 für v2 `972b795d6453a163589053e9eb812c43a959ddf350bfcd92943d4c0b22c66118`

[xmas26-submission-v3.zip](xmas26-submission-v3.zip) enthält das Spline-Modell mit zeitlich veränderlicher Bewegung. Der offizielle Offline-Checker hat die Vorhersagen reproduziert. Das Modell erreicht 0,22685 und 0,23029 auf den Entwicklungsfalten und 0,22092 auf dem wiederverwendeten 120-Fälle-Benchmark. V1 bleibt die eingereichte Version. [Modellvergleich](../docs/MODELS.md#time-varying-motion-and-shared-destination-model)

SHA-256 für v3 `8b91a17bdd1c55cfb4a1db37daf102437f20f06376fb03201f9e782ccd7fef57`

Das offizielle Packwerkzeug schreibt neue ZIPs zunächst außerhalb von `xmas-entry`. Nach dem Check kann das geprüfte Archiv hier unter einem neuen Dateinamen abgelegt werden.

# Vendored SDK
Meta Muse Gadget SDK: https://github.com/meta/muse-gadget-sdk
Revision 2321ad832cfbcdbd26fb063db3a6029d80d7ec4e (2026-12-23).
Apache-2.0, see LICENSE. Unmodified Python modules from linux/src/musegadget.
Voice/video/wake-word code, command-line entrypoints and system installers are omitted.
The service's command executor module is an import dependency only; the prototype
uses an explicit deny-all executor and never invokes the stock executor.

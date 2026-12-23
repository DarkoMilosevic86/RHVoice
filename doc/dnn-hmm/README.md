# DNN-HMM za RHVoice — analiza, plan i status

Grana: `DNN-HMM`. Ovaj dokument je radni dnevnik projekta: šta je urađeno, šta sledi,
šta treba instalirati i kako se testira. Ažurira se posle svake faze.

---

## 1. Kako RHVoice danas sintetiše govor

```
tekst → jezička obrada (language.cpp, lts, fst, dtree, userdict)
      → HTS full-context labele (hts_labeller.cpp, labelling.xml jezika)
      → str_hts_engine_impl::do_synthesize()            [src/core/str_hts_engine_impl.cpp]
          ├─ HTS_Engine_generate_state_sequence_from_strings
          │    └─ HTS_SStreamSet_create                  [src/hts_engine/HTS_sstream.c]
          │         za svaku labelu: STABLO trajanja → mean po stanju (5 stanja)
          │         za svako stanje i stream (mgc, lf0, bap): STABLO → mean/vari/msd
          ├─ apply_break_times / copy_units (unit_db)     ← prepisuju parametre posle stabala
          ├─ HTS_Engine_generate_parameter_sequence      (MLPG, uz delta prozore)
          └─ hts_vocoder_wrapper → MGLSA + mešana pobuda (bpf.txt) → zvuk
```

Važne činjenice:

* **Glas = `voice.data`** (stabla + Gausovi PDF-ovi, HTS voice format 1.0), 2–3 MB po
  frekvenciji (`16000/`, `24000/`). Zato su glasovi kompaktni.
* **Sinteza je "streaming"**: labele se obrađuju u prozorima (`view_size`, `fixed_size`),
  sa pamćenjem parametara između prozora (`save_params`/`restore_params`). Svaka nova
  komponenta mora raditi lokalno (po labeli/stanju), ne nad celom rečenicom.
* **Kompatibilnost**: `voice.cpp` prihvata svaki `format>=3` bez gornje granice. Stari
  RHVoice bi učitao novi glas i oslonio se na `voice.data`. Zato **DNN glas uvek mora
  imati i `voice.data` (stabla) kao rezervu** — stari engine koristi stabla, novi DNN.
* **Trening** (Linux): `src/scripts/general/voice-building-utils` + HTS 2.x/HTK. Već daje
  sve što DNN treba: poravnanja po stanjima (HSMMAlign), mgc/lf0/bap obeležja,
  skup pitanja (`make-questions`), format labele (`labelling.xml`).

## 2. Šta je ovde "DNN-HMM"

HMM ostaje kao struktura (5 stanja po fonemu, poravnanje, MLPG), a **neuronska mreža
zamenjuje stabla odluke**. Ulaz mreže je vektor odgovora na pitanja iz labele, izlaz su
akustički parametri. Vokoder i MLPG ostaju isti.

Izabrana varijanta: **DNN po stanju** (state-level).

| | DNN po stanju (izabrano) | DNN po frejmu (Merlin) |
|---|---|---|
| izlaz | mean (+delta, +delta²) po stanju, msd, trajanje | parametri za svaki frejm |
| uklapanje | tačno na mesto stabala; streaming, MLPG, pitch editor, `dur_mod`, pauze, unit_db rade bez izmena | novi streaming put, prepravka MLPG ulaza |
| CPU | ~250 prolaza kroz mrežu po sekundi govora | ~200 prolaza/s, ali veća mreža |
| rizik | nizak | srednji/visok |

### Da li radi na CPU? Da.

Primer mreže: ~1500 ulaza → 3×256 (tanh) → ~250 izlaza ≈ 0,6 M parametara.
~1,2 MFLOP po prolazu × ~250 prolaza/s ≈ **0,3 GFLOP/s** — ispod 1% jednog jezgra
desktopa, izvodljivo i na starim Android uređajima, bez SIMD-a. Veličina: int8 ≈ 0,6 MB.

Ograničenje: vokoder (MGLSA + mešana pobuda) ostaje isti, pa ostaje i deo "HTS zvuka".
Poboljšanje dolazi od bolje prozodije i manje "zaglađene" boje. Neuronski vokoder
(npr. LPCNet) je posebna, kasnija faza.

## 3. Arhitektura rešenja

### 3.1 Engine (C/C++)

* `src/hts_engine/HTS_engine.h` — nova struktura `RHVoice_model_override` u `HTS_ModelSet`
  (pokazivači na funkcije `get_duration` / `get_parameter`). Podrazumevano NULL ⇒
  **ponašanje identično kao pre**.
* `src/hts_engine/HTS_sstream.c` — ako je override postavljen i vrati uspeh, koristi se
  DNN; ako vrati neuspeh, za tu labelu/stanje koristi se stablo (sigurna rezerva).
  Sva postojeća logika trajanja ostaje: `dur_mod`, brzina, zaokruživanje, prvi fonem.
* `src/core/dnn_model.cpp`, `src/include/core/dnn_model.hpp` — učitavanje `dnn.data`,
  računanje ulaznih obeležja iz labele, inferencija (f32/f16/int8), keš po labeli.
* `src/core/str_hts_engine_impl.cpp` — ako postoji `<model_path>/dnn.data` i
  `use_dnn` nije isključen, učita se, proveri se da li dimenzije odgovaraju
  `voice.data` i postavi override. Bilo kakva greška ⇒ glas radi sa stablima.
* Isključivanje: `use_dnn=false` u `voice.params` glasa, ili promenljiva okruženja
  `RHVOICE_DNN=0` (za A/B poređenje na istom glasu).
* Dijagnostika: `RHVOICE_DNN_DEBUG=1` ispisuje na stderr zašto `dnn.data` nije
  prihvaćen (oštećen fajl, dimenzije ne odgovaraju `voice.data`...).
* Jedan učitan model se deli između svih instanci engine-a (`load_shared_model`);
  svaka instanca ima svoj `dnn::runtime` (bafere i keš), pa nema deljenog
  promenljivog stanja između niti.
* f16 težine se pri učitavanju pretvaraju u f32 (manji fajl, ista brzina); int8
  ostaju int8 i u memoriji.

### 3.2 Format `dnn.data` (verzije 1 i 2)

Binarni, little-endian. `str` = `u16 dužina` + bajtovi (UTF-8, bez nule).

```
char[8]  magic = "RHVDNN\0\1"
u32      version = 1 ili 2         (engine čita obe; trening podrazumevano piše 2)
u32      num_states                    (mora = NUM_STATES iz voice.data)
u32      num_streams                   (mora = NUM_STREAMS)
  za svaki stream: u32 vector_length, u32 num_windows, u32 is_msd
--- format labele (iz labelling.xml) ---
str      leading                       (tekst pre prvog polja, obično "")
u32      num_fields
  za svako polje: str suffix           (tekst posle vrednosti polja; poslednji može biti "")
--- ulazna obeležja ---
u32      num_questions                 (binarna: 1 ako se bilo koji obrazac poklapa)
  za svako pitanje: u32 num_patterns, pa num_patterns × str (glob: * i ?)
u32      num_numeric                   (brojčana: celobrojna vrednost polja, "x"/greška ⇒ 0)
  za svako: u32 field_index
--- mreža trajanja ---   ulaz = Q + N, izlaz = num_states (frejmovi, pre dur_mod)
network
f32[num_states] dur_var                (globalna varijansa; engine je trenutno ne koristi)
--- akustička mreža ---  ulaz = Q + N + num_states (one-hot stanja)
network                                 izlaz = Σ_s vector_length·num_windows  (mean)
                                                + broj msd streamova (logit verovatnoće zvučnosti)
                                                + [samo v2] Σ_s vector_length·num_windows (log varijanse)
f32[num_states][Σ_s vector_length·num_windows] var
                                        v1: varijanse po stanju (iste za sve foneme)
                                        v2: donje granice; varijansa = max(exp(min(log_var, 30)), var)
char[4]  "END!"
```

`network`:
```
u32 input_dim;  f32[input_dim] in_mean; f32[input_dim] in_scale      x' = (x − mean)·scale
u32 num_layers
  sloj: u32 in, u32 out, u32 activation (0 linear, 1 tanh, 2 relu, 3 sigmoid),
        u32 dtype (0 f32, 1 f16, 2 int8)
        f32: f32[out·in]   | f16: u16[out·in]   | int8: f32[out] row_scale, i8[out·in]
        (redosled težina: red po red, W[o][i])
        f32[out] bias
u32 output_dim; f32[output_dim] out_mean; f32[output_dim] out_std   y = y'·std + mean
```

Pravila koja trening MORA poštovati:
* isti delta prozori kao u `voice.data` (`*.win1..3`),
* isti skup pitanja i isti format labele kao jezik glasa,
* trajanja u frejmovima na osnovnom `FRAME_PERIOD`,
* glob poklapanje (`*`, `?`) nad celim stringom labele — isto u Pythonu i C++.

### 3.3 Alati

* `RHVoice-dnn-tool` (gradi se samo sa `scons dev=True`, u `src/utils/`):
  * `info <dnn.data>` — ispis zaglavlja, slojeva, veličine;
  * `run <dnn.data> <fajl_sa_labelama>` — izlazi mreže za svaku labelu;
  * `check <dnn.data> <testvectors.txt>` — poređenje sa Python referencom (exit ≠ 0 pri grešci).
* `src/scripts/dnn/rhvoice_dnn.py` (Python 3 + numpy):
  * pisanje/čitanje `dnn.data`, referentna inferencija identična C++ kodu;
  * `make-test-model` — model sa slučajnim težinama za glas (pitanja se vade iz
    `voice.data`), za proveru formata i engine-a. **Govor sa njim je besmislen** — služi
    samo da se dokaže da lanac radi.
  * `make-testvectors` — referentni izlazi za `RHVoice-dnn-tool check`.

## 4. Faze i status

### Faza 1 — engine (završeno na Windowsu, čeka proveru na Linux VM)
- [x] Analiza i dokument
- [x] Hook u HTS (`RHVoice_model_override`), bez promene ponašanja kad nije postavljen
- [x] `dnn_model` (format, obeležja, inferencija)
- [x] Integracija u `str_hts_engine_impl` + `use_dnn` / `RHVOICE_DNN` / `RHVOICE_DNN_DEBUG`
- [x] Ugradnja u SCons (`src/core/SConscript`) — CMake (`file(GLOB)`) i Android.mk (`wildcard`) sami pokupe novi `.cpp`
- [x] `RHVoice-dnn-tool` u `scons dev=True` (i u CMake `src/utils`)
- [x] `rhvoice_dnn.py` (writer, reader, referenca, test model, testvectors)
- [x] Test: postojeći glasovi daju identičan izlaz sa i bez izmena
- [x] Test: C++ inferencija = Python referenca
- [ ] Ista provera na Linux VM

Rezultati testova (Windows, MSVC 14.5, x64, glas Alan 24 kHz, 2026-12-21):

| test | rezultat |
|---|---|
| WAV originalni kod vs. novi kod bez `dnn.data` (standard i `-q min`) | bit-identičan (isti md5) |
| `RHVOICE_DNN=0` sa `dnn.data` u glasu | bit-identičan originalu |
| oštećen `dnn.data` | odbijen ("unexpected end of file"), glas radi sa stablima, bit-identičan |
| `dnn.data` pogrešnih dimenzija (24k model u `16000/`) | odbijen ("vector length differs"), glas radi sa stablima |
| sinteza sa test modelom: standard, `-q max`, `-r 0`, `-r 100`, `-t 80`, `-w 1` | radi, bez pada |
| `RHVoice-dnn-tool check` (f32, f16, int8; 53 labele, 109 392 vrednosti) | OK, max razlika ≈ 1,2·10⁻⁶ |
| `RHVoice-dnn-tool bench` (int8, 1469 ulaza, 3×256) | ≈ 3,1 ms po labeli ⇒ ≈ 3,7 % jednog jezgra |
| veličina test modela (int8, 3×256, obe mreže) | 1,13 MB (voice.data istog glasa: 2,2 MB) |

Napomena za bench: najveći deo vremena odlazi na poklapanje 1414 pitanja (glob);
to je kandidat za optimizaciju u Fazi 3 (npr. pretprocesirani obrasci).

### Faza 2 — trening (kod gotov, čeka pravi glas na Linux VM)
- [x] `voice-building-utils train-dnn` (faze `align`, `prepare`, `train`)
- [x] Poravnanja po stanjima: `HSMMAlign -f` sa finalnim HTS modelima (`re_clustered.mmf.embedded.gz`)
- [x] Ciljevi po stanju iz `data/cmp` (isti delta prozori kao stabla): mean, msd (udeo zvučnih
      frejmova), trajanje u frejmovima; globalne varijanse = prosečna varijansa unutar stanja
      (sa donjom granicom kao u HTS-u)
- [x] Trening u PyTorch-u (CPU ili CUDA), validacija na svakom 20. iskazu, early stopping
- [x] Kvantizacija (int8 / f16 / f32) + izvoz `dnn.data` + izveštaj + testvectors
- [x] `"use_dnn": true` u `training.cfg`: `export-voice` sam trenira (ako treba) i izvozi
      `dnn.data` uz `voice.data`; `dnn_*` ključevi za podešavanja; bez `use_dnn` sve kao ranije
      (zastareli `dnn.data` u izvezenom glasu se briše)
- [x] Test na sintetičkom korpusu (Windows): ceo lanac prepare → train → check → sinteza
- [x] Prvi pravi glas na VM (Kvetoslava-beta, slovački, 2026-12-22): radi
- [ ] Podešavanje kvaliteta (vidi "Prvi pravi glas" ispod)

Novi fajlovi: `src/scripts/dnn/train_dnn.py` (trener), izmene u
`src/scripts/general/voice-building-utils` (`train-dnn`, `export-voice`).

Rezultat testa na sintetičkom korpusu (200 iskaza, 19 324 fonema; vrednosti zavise od
fonema + šum; 25 epoha, CPU, ≈ 2 min):

| | DNN int8 | DNN f32 | trivijalni prediktor |
|---|---|---|---|
| trajanje, RMSE po fonemu | 0,57 ms | 0,57 ms | 13,0 ms |
| mgc, MCD po stanju | 1,73 dB | 1,71 dB | 19,0 dB |
| lf0, RMSE | 24,7 centi | 24,6 centi | — |
| V/UV greška | 0 % | 0 % | — |
| `RHVoice-dnn-tool check` | OK (max razlika 1·10⁻⁵) | | |

(Brojevi sa sintetičkim podacima samo dokazuju da lanac uči i da je int8 ≈ f32;
pravi brojevi dolaze sa pravim glasom.)

#### Prvi pravi glas: Kvetoslava-beta (2026-12-22)

`dnn.report.json` (5000 fonema za proveru, int8):

| | DNN | trivijalni prediktor |
|---|---|---|
| trajanje, RMSE po fonemu | 30,8 ms | 51,1 ms |
| mgc, MCD po stanju | 4,05 dB | 9,70 dB |
| lf0, RMSE | 212 centi | — |
| V/UV greška | 2,2 % | — |
| int8 vs f32 | isto | |

Slušni utisak: **znatno prirodnije od stabala**, ali **metalniji zvuk** i povremeno
**dizanje glasa** u nekim segmentima.

Hipoteze (redom po verovatnoći) i šta proveriti:
1. Metalni zvuk — globalne varijanse (po poziciji stanja) umesto varijansi po listu stabla
   menjaju odnos statičkih i delta obeležja u MLPG-u; mreža koja predviđa i varijanse
   (Faza 3) je najverovatnije pravo rešenje. Brza provera: `beta` (postfilter) u
   `voice.params`, npr. 0.2 i 0.6, i poslušati da li se metal menja.
2. Metalni/zujav zvuk — `bap` (aperiodičnost) previše "usrednjena" ⇒ previše periodična
   pobuda; proveriti kroz eksperiment sa varijansama/bap težinom.
3. Dizanje glasa — greške lf0 (212 centi); proveriti na kojim mestima (kraj fraze,
   pitanje, naglasak) i da li se ponavlja na istom tekstu.

Napomena: sinteza je deterministička — isti tekst uvek daje isti zvuk; različit rezultat
daje samo novi trening (drugi seed / parametri).

#### Drugi glas: Marija-beta (hrvatski, 2026-12-23), format v2

Stari korpus od 1332 rečenice (41 016 fonema), f0: `rmvpe`, opseg 100–400 Hz (ručno, bez
`guess-f0-range`), `dnn_variances=predicted`. `dnn.report.json` (2448 fonema za proveru, int8):

| | DNN | trivijalni prediktor |
|---|---|---|
| trajanje, RMSE po fonemu (sa pauzama) | 103,1 ms | 306,5 ms |
| mgc, MCD po stanju | 4,07 dB | 8,04 dB |
| lf0, RMSE | 268 centi | — |
| V/UV greška | 5,3 % | — |
| kalibracija varijansi (medijana) | 0,98 | — |

Slušni utisak: **nema metalnog zvuka**; **brzina se menja pri čitanju** (ni govornica na
snimcima nije čitala ujednačeno). Nije čist dokaz da su to rešile varijanse: u odnosu na
Kvetoslavu su drugačiji i glas i korpus (i možda metoda za f0). Čist test: isti glas sa
`"dnn_variances": "fixed"`.

Još 5000 rečenica generisanih OmniVoice-om nije korišćeno: ima mnogo neispravnih snimaka i
segmentacija pada. Pre upotrebe ih treba filtrirati.

#### Šta `train-dnn` radi i gde šta završava

Pokreće se u radnom folderu glasa (gde su `training.cfg`, `data/`, `models/`), posle
normalnog HTS treninga. Koristi verziju iz `scripts/Config.pm` (ili `--version N`).

| faza | ulaz | izlaz |
|---|---|---|
| `align` | `models/qst001/verN/{cmp,dur}/re_clustered.mmf.embedded.gz`, `data/labels/full.mlf`, `data/scp/train.scp` | `dnn/verN/align/*.lab` |
| `prepare` | poravnanja, `data/cmp/*.cmp`, `voices/qst001/verN/RHVoice_<speaker>.htsvoice`, `data/questions/questions_qst001.hed`, `labelling.xml` jezika | `dnn/verN/data.npz` |
| `train` | `data.npz` | `dnn/verN/dnn.data`, `dnn.report.json`, `dnn.testvectors.txt`, `dnn.test.lab` |

Ceo ispis treninga (epohe, greške) se uvek dopisuje i u `dnn/verN/train-dnn.log`,
i kad automatizovana skripta sakriva izlaz.

Veličina glasa: engine pri radu čita samo `voice.data`, `bpf.txt`, `dnn.data` (i opcione
`*.patch`, `eq.txt`, `units.*`). Fajlovi `*.pdf`, `*.win*`, `tree-*.inf` koje `export-voice`
ostavlja su međukoraci — mnogi objavljeni glasovi (npr. mateo, zdenek, ondro) ih nemaju.
Primer Kvetoslava-beta: ceo folder 14 MB, od toga `voice.data` 6,2 MB, `dnn.data` 1,2 MB,
a ≈ 6,4 MB su ti međufajlovi.

Numerička polja (pozicije, brojevi slogova...) biraju se automatski iz `labelling.xml`:
polja čije su sve vrednosti celi brojevi (ili `x`) i koja imaju bar 3 različite vrednosti.

### Faza 3 — dorade (redom po važnosti)

DNN ne zavisi od jezika: ulazi su pitanja i polja iz `labelling.xml` i `.hed` tog jezika.
Radi za svaki glas istreniran HTS skriptama RHVoice-a (Kvetoslava — slovački, bez ijedne
izmene koda). Postojeći glasovi bez radnog foldera moraju se ponovo trenirati.

Kvalitet zvuka:
- [x] Varijanse koje predviđa mreža (format v2, 2026-12-22) — kandidat za metalni zvuk;
      na Mariji-beta nema metalnog zvuka (2026-12-23). Engine i dalje čita v1 (Kvetoslavin v1
      `dnn.data` daje bit-identičan zvuk kao pre). Detalji ispod („Varijanse“).
- [x] lf0: bolje modelovanje tona (dizanje glasa), `dnn_lf0` = `smooth` (podrazumevano, 2026-12-23) —
      na Mariji-beta (24 kHz) življa intonacija, slušno bolje. Detalji ispod („Ton“).
- [ ] bap: proveriti usrednjavanje (zujav/metalan zvuk)
- [x] Neujednačena brzina (Marija-beta): `dnn_tempo` = `even` (podrazumevano, 2026-12-23) —
      na Mariji-beta slušno u redu, ali merenje ne pokazuje jasan dobitak. Detalji ispod („Tempo“).
- [x] Trajanja: mreža uči i trajanje celog fonema (`--dur-phone-weight`, 2026-12-23). Detalji ispod.
- [x] Mutan zvuk („kifla u ustima“): `dnn_variation`, a za stare glasove `clarity` (2026-12-23) —
      slušni test (probni snimci): oba bolja. Detalji ispod („Mutan zvuk“).
- [x] Ton različit od rečenice do rečenice: `dnn_lf0_level` = `even` (2026-12-23). Detalji ispod.

Šapat na kraju rečenice (`dnn_vowels`, 2026-12-23):
* Marija-beta je na tački prelazila u šapat. Mereno na 35 rečenica koje se završavaju
  samoglasnikom (zvučni deo poslednjih 0,3 s / broj šaptavih krajeva): snimci 51 % / 9,
  stabla 82 % / 0, DNN 72 % / 4. Govornica šapuće, a mreža to nauči.
* Nije uzrok: donja granica f0 od 100 Hz (≈ 1 % rečenica), niti prag `voicing` u
  `voice.params` (0.5–0.1 skoro bez razlike).
* `voiced`: bezvučna stanja samoglasnika (`vc="+"` u `phonemes.xml`) uče se kao zvučna, a
  njihov `bap` (šum) se ne uči. Suglasnici su nepromenjeni.
* Rezultat (Marija-beta, ponovo treniran samo DNN, 2026-12-23): šaptavih krajeva 4 → 0 od 35,
  zvučni deo 72 → 79 %, visina na kraju nepromenjena (0,75 proseka; snimci 0,73). Slušni test: u redu.
* `original`: kao na snimcima.

Ton (`dnn_lf0`):
* `smooth`: mreža uči neprekidnu krivu tona. Stanja bez f0 dobijaju vrednost interpoliranu
  između susednih zvučnih stanja iste fraze (nikad preko pauze), sa težinom 0,3; poslednji
  slog fraze ima duplu težinu; velike greške (oktavni skokovi u f0) utiču slabije (Huber).
* lf0 ima svoju težinu u treningu (`--lf0-weight` 0.1). Ranije je bio samo 3 od 117 vrednosti
  u zajedničkoj grešci, pa je na učenje uticao vrlo malo.
* `original`: stari način.
* Menja se samo faza `train`; format i engine su isti.
* Sintetički test (poznata prava intonacija; 2 skupa, 3 poređenja, 8–10 epoha), greška tona na
  kraju fraze: 70 → 38, 107 → 50, 95 → 29 centi. Ukupna greška: 46 → 49, 78 → 48, 62 → 51 centi.
  Greška spektra: 4,72 → 4,91, 4,90 → 4,87, 4,88 → 4,92 dB.
* Marija-beta, 24 kHz (2026-12-23), slušni test: bolje. Greška po stanju je skoro ista (265,3 → 264,6 centi;
  trivijalni prediktor 314,8), spektar takođe (4,08 dB). Razlika se vidi u zvuku, na 35 rečenica
  (uglavnom iz trening skupa), u centima:

  | | pre | `smooth` | snimci |
  |---|---|---|---|
  | promenljivost tona u rečenici | 217 | 253 | 359 |
  | najviši delovi rečenice iznad sredine | 322 | 443 | 735 |
  | ton na samom kraju | −457 | −494 | −477 |
  | šaptavi krajevi | 0 | 0 | 9 |

  Najviši delovi su bliži snimku u 34 od 35 rečenica. Intonacija je i dalje ravnija nego na snimcima.
* Novo u `dnn.report.json`: `lf0_median_abs_cents` (ne zavisi od grešaka u izdvajanju f0),
  `lf0_rmse_cents_phrase_end`, `lf0_bias_cents_phrase_end` (iznad 0: glas je na kraju fraze viši
  nego na snimcima) i `lf0_rmse_cents` za trivijalni prediktor.

Merenja ispod su na podacima napravljenim lokalno od Marijinih snimaka (1332 rečenice, 41 034 fonema;
poravnanje modelom Marija-beta, f0 iz WORLD-a), na rečenicama van treninga.

* Trajanje celog fonema: greška 37,3 → 31,7 ms, korelacija sa snimkom 0,735 → 0,801. Veća mreža za
  trajanja je lošija (34,8 ms); jači dropout neznatno bolji (31,1), ali skraćuje pauze.
* `dnn_lf0_level` = `even`: prosečna visina svake rečenice svodi se na prosek glasa, jer mreža iz teksta
  ne može da zna da je rečenica pročitana višim glasom. Medijana greške tona unutar rečenice
  173 → 168 centi, korelacija 0,46 → 0,49, spektar 4,80 → 4,77 dB. `original`: kao na snimcima.
* Dropout 0,3 u mreži za zvuk je lošiji (5,01 umesto 4,78 dB).

Mutan zvuk (`dnn_variation`, `dnn_lf0_variation`, `clarity`):
* Vokoder nije uzrok. Rasipanje mgc koeficijenata u odnosu na snimak (1,00 = kao snimak), Marija, 24 rečenice:

  | | c2–5 | c6–12 | c13–20 | c21–30 |
  |---|---|---|---|---|
  | snimak kroz vokoder, `beta` 0 | 1,01 | 1,01 | 1,04 | 1,04 |
  | stabla, `beta` 0 | 0,81 | 0,67 | 0,59 | 0,59 |
  | DNN, `beta` 0 | 0,77 | 0,64 | 0,55 | 0,56 |
  | stabla, `beta` 0.4 | 1,13 | 0,92 | 0,77 | 0,72 |
  | DNN, `beta` 0.4 | 1,07 | 0,87 | 0,72 | 0,67 |

  Modeli predviđaju proseke, pa se spektar premalo pomera; `beta` pojačava sve koeficijente isto.
* DNN: posle treninga se za svaki koeficijent izmeri koliko je pokreta izgubljeno i pri izvozu se to
  nadoknadi (izlazni sloj mreže), uz uračunat `beta` iz `voice.params`. Engine i format su isti.
  `dnn_variation`: 0 = isključeno, 1 = potpuno; `dnn_lf0_variation`: isto za ton (podrazumevano 0.3).
  Rezultat na 13 rečenica van treninga (lokalni trening, `beta` 0.4): 0,95 / 0,98 / 0,96 / 0,94.
  Oštriji spektar je i glasniji (≈ 1 dB), pa bi se najglasniji delovi odsecali; trener to sam nadoknadi.
  `mgc_state_mcd_db` i `lf0_rmse_cents` u izveštaju zato malo **porastu** (4,78 → 4,88 dB): prosek je uvek
  najmanja greška, ali zvuči mutno. Za poređenje sa starim izveštajima: `"dnn_variation": 0`.
* `dnn_hidden` 512 umesto 256: spektar bolji ≈ 3 % (4,64 dB), ali znatno veći i sporiji model; nije uključeno.
* Stari glasovi: novo podešavanje `clarity` u `voice.params` (0–1), **podrazumevano 1** (odluka 2026-12-23,
  posle slušnog testa). Marija-beta sa stablima: c13–20 0,78 → 0,90, c21–30 0,71 → 0,81.
  Ne važi za glas dok radi sa DNN-om. Ide kao zaseban PR.
  * Time stari glasovi u novom RHVoice-u **više ne zvuče isto kao pre**. `clarity=0` vraća bit-identičan
    zvuk (8 glasova × 2 frekvencije). O podrazumevanoj vrednosti u zvaničnom RHVoice-u odlučuje Olga.
  * Provera na 67 glasova (24 kHz): bez odsecanja, glasnoća −0,9 do +1,1 dB (prosek −0,5).
* Zaštita filtera (`clarity` i DNN glasovi): MLSA filter je stabilan samo do određene oštrine spektra
  (oko 6 za Pade red 5). Bez zaštite je Michal-Rus sa `clarity=1` „pukao“ na punu glasnoću. Za svaki
  okvir se proverava granica (5,5) i oštrina se smanjuje samo tu.

Marija-beta sa svim novim podešavanjima (trening na VM, 2026-12-23). Slušni test na pesmi: DNN glas je
**mnogo bolji od zvanične Marije** („dva različita sveta“). `dnn.report.json`, int8:

| | prethodni trening | novi |
|---|---|---|
| trajanje, RMSE po fonemu (sa pauzama) | 110,9 ms | 95,1 ms |
| trajanje, RMSE bez pauza | 45,2 ms | 47,2 ms |
| prosečna pauza (snimci 664 ms) | 562 ms | 632 ms |
| razlike u tempu između rečenica (snimci 3,6 %) | 4,6 % | 8,1 % |
| mgc, MCD po stanju | 4,08 dB | 4,17 dB (očekivano zbog `dnn_variation`) |
| lf0, RMSE | 264,6 centi | 276,3 centi (delom zbog `dnn_lf0_level` i `dnn_lf0_variation`) |
| ton na kraju fraze u odnosu na snimke | +32 centi | +15 centi |
| V/UV greška | 4,6 % | 4,4 % |

* Tempo: provereno na lokalnim podacima, po 4 treninga (različit seed), samo mreža za trajanja.
  Sa `--dur-phone-weight` 1 umesto 0 razlike u tempu su 3,8 → 5,0 % (snimci 4,0 %), ali više prate
  snimke (korelacija 0,05 → 0,44), a greška bez pauza je 30,6 → 29,9 ms. Zato podrazumevana vrednost ostaje 1.
* `tempo_spread_percent` je nepouzdan: računa se samo iz rečenica sa bar 20 fonema, a takvih je u
  lokalnom skupu za proveru svega 13. Skok na 8,1 % na VM time nije
  objašnjen do kraja, ali se ne čuje: brzina na slušnom testu više ne „preskače“. Tempo se ne dira.

Tempo (`dnn_tempo`):
* `even`: izmeri se brzina svake rečenice (bez pauza, u odnosu na prosek istog fonema na
  istom mestu u frazi) i trajanja se svedu na prosečan tempo; uz to duge pauze imaju manju
  težinu, da ne dominiraju greškom. Promene tempa usred rečenice ovo ne ispravlja.
* `original`: trajanja kao na snimcima.
* Menja se samo faza `train`; format i engine su isti.
* Sintetički test (3 skupa, 900 rečenica, tempo ±12 %), greška prema pravom prosečnom
  trajanju: 8,6 → 7,1 ms, 7,8 → 6,1 ms, 7,7 → 6,7 ms; prosečna pauza ostaje u okviru
  ≈ 10 % snimljene. Dobitak na pravom glasu tek treba proveriti.
* Marija-beta (2026-12-23): `tempo_spread_percent` je 4,6 % (snimci 3,6 %), dakle mreža tempo i dalje
  menja od rečenice do rečenice, verovatno prema osobinama same rečenice; pauze 562 ms (snimci 664 ms).
* Novo u `dnn.report.json`: `dur_rmse_ms_per_speech_phone` (bez pauza), `pause_mean_ms`,
  `tempo_spread_percent` (razlike u brzini između rečenica: mreža i `_recorded` snimci).

Veličina: međufajlove koje `export-voice` ostavlja (`*.pdf`, `*.win*`, `tree-*.inf`) ne
diramo kod starih glasova — to je postojeće ponašanje Olginih skripti. Sa `use_dnn` se ne prave.

Brzina:
- [ ] Brže poklapanje pitanja (sada glob po labeli)
- [ ] SIMD (SSE/NEON) za matrično množenje

Ostalo:
- [x] Deljenje modela među instancama engine-a (`load_shared_model`)
- [ ] Regresiona provera na Linux VM (Faza 1)
- [ ] Uputstvo na engleskom za RHVoice wiki (stranica o pravljenju glasa)

### Faza 4 — neuronski vokoder (eksperiment, posle stabilnih DNN glasova)

Ideja: DNN glas dobija neuronski vokoder, a stari glasovi rade kao i do sada, sa stablima i
MGLSA (vidi odluku ispod).

* Merilo: odziv i opterećenje procesora **ne lošije od Piper-a** (Piper je referenca za
  „dovoljno brzo“ na CPU), uz što manji fajl po glasu.
* Kandidati: lagani vokoderi za CPU (npr. LPCNet-tip: LPC + mala rekurentna mreža), koji
  rade u realnom vremenu na jednom jezgru.
* Posledica: DNN bi morao da predviđa obeležja koja taj vokoder traži (drugačija od mgc/bap),
  pa je to novi trening i novi format; Faza 2/3 ostaje kao osnova.
* Prvo meriti: vreme do prvog zvuka (bitno za NVDA), CPU %, veličina, pa tek onda kvalitet.

#### Proba van RHVoice-a (Marija, 2026-12-23)

Četiri prave rečenice; neuronski vokoder je gotov Vocos (`charactr/vocos-mel-24khz`,
13,5 M parametara), bez doterivanja na Mariji. Stari vokoder je ponovljen u Pythonu
(mgc reda 30, 7 bap opsega, `bpf.txt` glasa, MLSA, bez postfiltera).

| | stari | Vocos |
|---|---|---|
| razlika mel spektra od originala | 4,4–4,8 dB | 1,1–1,2 dB |
| CPU, jedna nit, razvojni računar | nije mereno | 3,4–4,3 % realnog vremena |

Slušni utisak: kod pravih snimaka razlike nisu velike; kod **sintetizovanog govora
neuronski je bolji**, a stari zvuči „kao da ima parče hleba u ustima“ (mutno). Dakle,
neuronski vokoder pomaže i sa sadašnjim, zaglađenim parametrima.
Ograničenje: Vocos je tu dobio mel izračunat iz gotovog zvuka RHVoice-a, a ne parametre mreže.

#### Odluka: DNN glas je zaseban tip glasa (2026-12-23)

* `"use_dnn": true` ⇒ izvozi se **samo** DNN glas: bez stabala, `voice.data` i starih međufajlova.
  Bez `use_dnn` sve ostaje kao do sada.
* Core: DNN glas ⇒ neuronski vokoder; stari glas ⇒ stabla i MGLSA, bez promene.
* Ovo zamenjuje raniji princip „DNN glas uvek ima `voice.data` kao rezervu“ (odeljak 1) kad
  Faza 4 bude gotova. Dotle izvoz ostaje kakav jeste.

Posledice:
* Ono što engine sada čita iz `voice.data` (frekvencija, trajanje frejma, delta prozori, alpha)
  mora da pređe u DNN fajl ⇒ nova verzija formata. Oštećen DNN fajl ⇒ glas ne radi, nema rezerve.
* Stari RHVoice ne može da koristi DNN glas. Provereno: glas bez `voice.data` se i dalje vidi u
  spisku, ali sinteza ne uspe („HTS Engine initialization error“), a `format` u `voice.info` to ne
  sprečava (prihvata se svaki `>=3`). Predlog: novi tip glasa koristi drugo ime opisnog fajla
  umesto `voice.info`, pa ga stari RHVoice uopšte ne prikaže.
* HTS trening zasad ostaje kao alat: iz njega dolaze poravnanja po stanjima (`HSMMAlign`).
  U glas ne ulazi ništa od toga. Kasnije proveriti da li se može skratiti.

#### Koraci (posle svakog se odlučuje da li se nastavlja)

1. **Bez treninga:** postfilter `beta` u `voice.params` (0.2 / 0.4 / 0.6 / 0.8) protiv mutnog zvuka.
2. **Ulaz:** sadašnji parametri mreže (mgc, lf0, bap) direktno u mali neuronski vokoder. Tako
   DNN, MLPG, brzina i visina ostaju kakvi jesu.
   Mel kao izlaz mreže samo ako ovo ne bude dovoljno dobro.
3. **Trening van engine-a** (PyTorch, GPU): mali kauzalni model, ciljno 1–2 M parametara
   (≈ 1–2 MB int8); prvo više govornika, pa doterivanje na glasu, i to na parametrima koje
   predviđa mreža (sa trajanjima sa snimka), ne samo na pravim. Slušni test protiv MGLSA.
4. **Merenje** pre pisanja engine-a: vreme do prvog zvuka, CPU i na slabijem uređaju, veličina.
5. **Engine i izvoz:** novi tip glasa (vidi odluku gore), vokoder radi u delovima; stari glasovi
   moraju dati bit-identičan zvuk kao pre.


## 5. Šta instalirati

### Windows (razvoj, ono što već koristiš)
Ništa novo za Fazu 1 — samo postojeći `scons dev=True` lanac.
Za Python skriptu: `pip install numpy`.
(Windows build u SConstruct-u traži WiX zbog instalera; bez njega se mogu graditi
samo ciljevi, npr. `scons dev=True build/windows/x86_64/test build/windows/x86_64/utils`
uz postavljen `WIXTOOLPATH`.)

### Linux VM
Build (Faza 1):
```
sudo apt install build-essential scons python3 python3-numpy pkg-config
scons dev=True
```

Trening (Faza 2) — **jedino novo je PyTorch**. Sve ostalo je postojeći lanac za
pravljenje glasova koji već koristiš (HTK 3.4.1 + HTS 2.3, SPTK, hts_engine, praat/reaper,
i Python paketi za `voice-building-utils`: numpy, scipy, tqdm, pyworld).

U istom Python okruženju (venv) iz kog pokrećeš `voice-building-utils`:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -c "import torch; print(torch.__version__)"
```
(CPU verzija je ≈ 200 MB i sasvim dovoljna. Ako VM ima NVIDIA GPU, može obična
`pip install torch`, pa `--device cuda`.)

Provera da HSMMAlign zna `-f` (poravnanje po stanjima):
```
HSMMAlign 2>&1 | grep -- "-f"      # treba da ispiše red sa "-f"
```

Resursi: za glas od 1–2 sata govora (≈ 50–100 hiljada fonema) treba ≈ 2–4 GB RAM-a;
trening na CPU-u traje okvirno 15–60 minuta.

## 6. Kako napraviti DNN glas (Faza 2, Linux VM)

Preduslov: RHVoice je izgrađen sa `scons dev=True` (zbog `RHVoice-dnn-tool`) i u
Python okruženju za `voice-building-utils` je instaliran `torch`.

### Automatski: `"use_dnn": true` u `training.cfg`

```json
{
...
"outdir": "...",
"use_dnn": true
}
```

Ništa drugo se ne menja u postupku (ni u tvojoj automatizovanoj skripti): kad dođe do
`voice-building-utils export-voice`, a `use_dnn` je uključen, on:

1. proveri da li `dnn/verN/dnn.data` postoji i da li je noviji od HTS modela te verzije
   (`.htsvoice` i `re_clustered.mmf.embedded.gz`); ako ne — pokrene ceo `train-dnn`
   (align → prepare → train);
2. ako su se od tada promenila `dnn_*` podešavanja u `training.cfg` ili sam trener
   (`TRAINER_VERSION` u `train_dnn.py`), trenira ponovo; kad može, samo fazu `train`.
   Stanje se pamti u `dnn/verN/dnn.config.json`. Model ručno istreniran sa drugim opcijama
   komandne linije se zadržava dok se ne promeni `training.cfg`;
3. kopira `dnn.data` u izvezeni glas, pored `voice.data`.

Skripta za automatizaciju poziva iste komande za oba tipa glasa; `voice-building-utils` sam
preskače ono što DNN glasu ne treba i ispiše „skipped, use_dnn is on“:

| komanda | sa `use_dnn` |
|---|---|
| `make-lpf` | preskače se (glas ne koristi te filtere) |
| `synth` | preskače se (probni zvuk starog vokodera) |
| `export-voice` | bez konverzije u `*.pdf`, `*.win*`, `tree-*.inf`; ako su ostali od ranije, briše ih iz izvezenog glasa; `bpf.txt` i `voice.data` ostaju |
| sve ostalo | radi kao i do sada, potrebno je i za DNN |

`voice.data` ostaje dok ne bude gotova Faza 4. Provereno na Mariji-beta (24 kHz): zvuk je
bit-identičan bez tih međufajlova, a glas je 8,5 umesto 15 MB (obe frekvencije).

Sa `"use_dnn": false` (ili bez tog ključa) glas se izvozi kao i ranije, samo sa
stablima; ako je u izvezenom folderu ostao stari `dnn.data`, briše se.

Opcije za `export-voice`: `--retrain-dnn` (ponovo treniraj i kad je model ažuran),
`--no-dnn` (ovaj put ne izvozi DNN, i pored `use_dnn`).

Podešavanja mreže mogu u `training.cfg` (sve opciono, ovo su podrazumevane vrednosti):

```json
"dnn_epochs": 60,
"dnn_hidden": 256,
"dnn_layers": 3,
"dnn_dur_hidden": 256,
"dnn_dur_layers": 2,
"dnn_dtype": "int8",
"dnn_variances": "predicted",
"dnn_tempo": "even",
"dnn_vowels": "voiced",
"dnn_lf0": "smooth",
"dnn_lf0_level": "even",
"dnn_variation": 1.0,
"dnn_lf0_variation": 0.3,
"dnn_device": "auto",
"dnn_jobs": 0,
"dnn_threads": 0,
"dnn_questions": null
```
(`dnn_jobs`/`dnn_threads` = 0 znači "svi procesori"; `dnn_device`: `auto`, `cpu`, `cuda`;
`dnn_variances`: `predicted` = mreža predviđa varijanse (v2), `fixed` = stari način (v1);
`dnn_tempo`: `even` = ujednačen tempo, `original` = kao na snimcima;
`dnn_vowels`: `voiced` = samoglasnici se uče kao zvučni, `original` = kao na snimcima;
`dnn_lf0`: `smooth` = neprekidna kriva tona, `original` = stari način;
`dnn_lf0_level`: `even` = sve rečenice u proseku iste visine, `original` = kao na snimcima;
`dnn_variation`, `dnn_lf0_variation`: 0–1, koliko se vraća izgubljenih pokreta spektra i tona;
`dnn_questions` = putanja do drugog `.hed` fajla.) Opcije komandne linije `train-dnn`
imaju prednost nad `training.cfg`.

### Ručno, korak po korak

```sh
cd <radni folder glasa>                        # tu su training.cfg, data/, models/
U=<RHVoice>/src/scripts/general/voice-building-utils
B=<RHVoice>/local/bin

python3 $U train-dnn                           # align + prepare + train (sve faze)
#   ili pojedinačno: --stage align | prepare | train
#   opcije: --epochs 60 --hidden 256 --layers 3 --dtype int8 --device auto --jobs 4

cat dnn/ver*/dnn.report.json                   # objektivne greške (vidi ispod)
$B/RHVoice-dnn-tool check dnn/verN/dnn.data dnn/verN/dnn.testvectors.txt   # mora: OK
$B/RHVoice-dnn-tool info  dnn/verN/dnn.data

python3 $U export-voice                        # sa "use_dnn": true kopira dnn.data
```

Slušni test (isti glas, isti tekst):
```sh
$B/RHVoice-test -p <Ime> -i /tmp/in.txt -o /tmp/dnn.wav
RHVOICE_DNN=0 $B/RHVoice-test -p <Ime> -i /tmp/in.txt -o /tmp/trees.wav
```
Ako se `dnn.data` ne prihvati, `RHVOICE_DNN_DEBUG=1` ispisuje razlog.

Kako čitati `dnn.report.json` (na odvojenom skupu iskaza, sa izvezenim int8 modelom):
* `dur_rmse_ms_per_phone` — greška trajanja fonema; dobro je ispod ≈ 25 ms;
* `mgc_state_mcd_db` — spektralna greška po stanju; poredi sa `baseline_mean_predictor`;
* `lf0_rmse_cents` — greška visine tona; dobro je ispod ≈ 200 centi;
* `vuv_error_percent` — greška zvučno/bezvučno; dobro je ispod ≈ 5 %;
* `float32` vs `exported` — gubitak zbog int8 kvantizacije; treba da bude zanemarljiv;
* `mcp_frame_nll`, `lf0_frame_nll`, `bap_frame_nll` — koliko varijanse odgovaraju frejmovima
  (niže je bolje); služi za poređenje `predicted` i `fixed` na istom glasu.

#### Varijanse (format v2)

MLPG odlučuje koliko da veruje statičkim, a koliko delta obeležjima na osnovu varijansi.
Kod stabala svaki list ima svoje; v1 je imao jednu tabelu po stanju za sve foneme, što je
najverovatniji uzrok metalnog zvuka. U v2 akustička mreža za svako stanje predviđa i log
varijansu svake dimenzije:
* gubitak: Gausov NLL frejmova stanja (rasipanje frejmova oko svoje srednje vrednosti +
  greška predviđene srednje vrednosti — isto što pokriva varijansa lista stabla), sa
  „zamrznutom“ srednjom vrednošću, da učenje varijansi ne kvari srednje vrednosti;
  težina `--var-weight` 0.5;
* posle treninga kalibracija po dimenziji na odvojenim iskazima (dropout i greške na
  trening skupu daju prevelike varijanse); ispis „Variance calibration“ u logu;
* donja granica kao u HTS-u: `--var-floor` 0.01 × globalna varijansa.

Sintetički test (200 iskaza, šum zavisan od fonema): kalibrisane varijanse, held-out
err/var = 1,00 (fiksne: 1,68 — potcenjene); `mcp_frame_nll` −4,93 naspram −4,83 (fiksne);
srednje vrednosti iste. C++ = Python (`RHVoice-dnn-tool check`, sada proverava i varijanse
koje idu u HTS), max razlika 1e-5.

**Da bi postojeći glas dobio v2, mora ponovo `prepare` i `train`** (nova polja u
`data.npz`): `export-voice --retrain-dnn` ili `train-dnn --stage prepare` pa `--stage train`
(poravnanje ne mora ponovo). Za A/B poređenje: `train-dnn --stage train --variances fixed`
daje stari v1 od istih podataka.

Ako nešto pođe naopako:
* "not a state-level alignment" — HSMMAlign nije dao stanja (proveri `-f`);
* "N values per frame, the voice needs M" — `data/cmp` ne odgovara `.htsvoice`
  (pogrešna verzija ili drugi parametri analize);
* "labels do not follow labelling.xml" — labele su pravljene sa drugim formatom jezika.

## 7. Kako testirati Fazu 1 na Linux VM

Sa `dev=True` programi idu u `local/bin` (biblioteke u `local/lib`) unutar
izvornog stabla, a podaci se čitaju direktno iz `data/`. Ako `local/bin` ne
postoji posle builda, pokreni `scons dev=True install`.

```sh
sudo apt install build-essential scons python3 python3-numpy pkg-config
scons dev=True
B=local/bin

# 1) Regresija: isti tekst sa originalnim kodom (grana master) i sa ovom granom,
#    bez dnn.data — WAV-ovi moraju biti identični
echo "Hello world. This is a test of the new acoustic model." > /tmp/in.txt
$B/RHVoice-test -p Alan -i /tmp/in.txt -o /tmp/new.wav
md5sum /tmp/new.wav        # uporedi sa WAV-om sa master grane

# 2) Labele za proveru (iz SSML-a)
echo '<speak xml:lang="en">Hello world. This is a test, number 42.</speak>' > /tmp/in.ssml
mkdir -p /tmp/labs && $B/RHVoice-make-hts-labels -p utt /tmp/in.ssml /tmp/labs
cat /tmp/labs/*.lab > /tmp/all.lab

# 3) Test model + poređenje C++ i Python
python3 src/scripts/dnn/rhvoice_dnn.py make-test-model \
    --voice-data data/voices/alan/24000/voice.data \
    --labelling data/languages/English/labelling.xml --out /tmp/dnn.data
python3 src/scripts/dnn/rhvoice_dnn.py make-testvectors \
    --model /tmp/dnn.data --labels /tmp/all.lab --out /tmp/tv.txt
$B/RHVoice-dnn-tool check /tmp/dnn.data /tmp/tv.txt      # mora: OK
$B/RHVoice-dnn-tool info  /tmp/dnn.data
$B/RHVoice-dnn-tool bench /tmp/dnn.data /tmp/all.lab

# 4) Sinteza sa test modelom (zvuk je besmislen — slučajne težine!)
cp /tmp/dnn.data data/voices/alan/24000/dnn.data
RHVOICE_DNN_DEBUG=1 $B/RHVoice-test -p Alan -i /tmp/in.txt -o /tmp/dnn.wav
RHVOICE_DNN=0       $B/RHVoice-test -p Alan -i /tmp/in.txt -o /tmp/off.wav
md5sum /tmp/off.wav /tmp/new.wav                          # moraju biti isti
rm data/voices/alan/24000/dnn.data                        # OBAVEZNO posle testa
```

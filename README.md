## Mape

- tasks - kaj sploh merimmo - specifikacija naloge
- reference - prave rešitve - naše ročno napisane rešitve v Antimony
- bench - kliče model, simululira
- runs - izhodi
- analysis - iz rezuiltatov v runs/ naredi tabele, grafe, ...
- scripts - pomožne skripte

## Polja v .yaml datotekah

- task_id - identifikator naloge
- name - ime
- difficulty - zahtevnost 1-5 (osnovna vrata ... sekvenčno vezje)
- prompt - prompt ki gre llm-ju
- inputs - vhodi vezja
- outputs - izhodi vezja
- truth_table / sequence - pravilnostna tabela oz. sekvenca vhodov in pravilnih izhodov
- canonical_solution - naša ročna rešitev
- kind - combinational ali sequential (za sr latch)
- simulation.t_end - čas simulacije (v urah) (samo combinational)
- simulation.n_points - koliko točk časovnega poteka se zabeleži (enakomerno čez celoten interval; ne vpliva na točnost, le na gostoto grafa)
- simulation.input_high / input_low - koncentraciji v nM za logično 1 in 0 (100 in 0)

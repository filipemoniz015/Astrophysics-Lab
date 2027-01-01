#!/bin/bash
# ---------------------------------------------------------------------
# Corre um modelo solar do MESA com um dado parametro de mistura (alpha)
# e um dado helio inicial (Y), e guarda tudo numa pasta propria.
#
# Uso (dentro da pasta solar-calib):
#     ./corre.sh ALPHA Y
# Exemplo:
#     ./corre.sh 1.91 0.28
#
# Resultados em LOGS/calib/a<ALPHA>_y<Y>/ :
#     history.data, profile*.data   (do MESA)
#     solar.mesa                    (para o GYRE)
#     inlist_project                (copia do inlist usado)
#     terminal.log                  (o que apareceu no terminal)
# ---------------------------------------------------------------------
set -e

if [ $# -ne 2 ]; then
    echo "Uso: ./corre.sh ALPHA Y    (por exemplo: ./corre.sh 1.91 0.28)"
    exit 1
fi
ALPHA=$1
Y=$2
PASTA="LOGS/calib/a${ALPHA}_y${Y}"

if [ -f "$PASTA/history.data" ]; then
    echo "Ja existe $PASTA/history.data. Apaga a pasta se quiseres repetir esta corrida."
    exit 1
fi
mkdir -p "$PASTA"

# 1. Alterar o inlist_project
#    - helio inicial e parametro de mistura
#    - pasta de resultados (so a linha ativa, sem ! a frente)
#    - sem janelas do pgstar (mais rapido) e sem esperar pelo Enter no fim
sed -i \
    -e "s/^\(\s*\)initial_y = .*/\1initial_y = ${Y}d0 ! calibracao/" \
    -e "s/^\(\s*\)mixing_length_alpha = .*/\1mixing_length_alpha = ${ALPHA} ! calibracao/" \
    -e "s|^\(\s*\)log_directory = .*|\1log_directory = '${PASTA}'|" \
    -e "s/^\(\s*\)pgstar_flag = .*/\1pgstar_flag = .false./" \
    -e "s/^\(\s*\)pause_before_terminate = .*/\1pause_before_terminate = .false./" \
    inlist_project

echo "=== Corrida alpha = ${ALPHA}, Y = ${Y} ==="
grep -n -E "^\s*(initial_y|mixing_length_alpha|log_directory) =" inlist_project
cp inlist_project "$PASTA/inlist_project"

# 2. Correr o MESA (demora ~20 min); a saida tambem fica em terminal.log
rm -f solar.mesa
./rn 2>&1 | tee "$PASTA/terminal.log"

# 3. Guardar o ficheiro para o GYRE e verificar como terminou
if [ -f solar.mesa ]; then
    cp solar.mesa "$PASTA/solar.mesa"
fi
echo
if grep -q "termination code: max_age" "$PASTA/terminal.log"; then
    echo "OK: o modelo chegou a max_age. Resultados em $PASTA"
    echo "Agora corre: python3 calib.py"
else
    echo "ATENCAO: o modelo nao terminou por max_age. Ve o fim de $PASTA/terminal.log"
fi

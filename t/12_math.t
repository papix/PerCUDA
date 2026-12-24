use v5.40;
use Test2::V0;
use lib 't/lib';
use PerCUDATest;
use PerCUDA;

my $KERNEL = <<'K';
my $x = thread_index();
my $v = $in->[$x];
my $w = $in2->[$x];
$out->[$x][0] = exp($v / 4);
$out->[$x][1] = log($v);
$out->[$x][2] = sin($v);
$out->[$x][3] = cos($v);
$out->[$x][4] = atan2($w, $v);
$out->[$x][5] = $v ** $w;
$out->[$x][6] = floor($v) + ceil($v) * 1000;
$out->[$x][7] = sqrt($v);
$out->[$x][8] = abs($v) ** 2.5 + 2 ** $w;
K
my @NAMES = qw(exp log sin cos atan2 pow floor/ceil sqrt pow2);

srand 7;
my @in = (0, -0.0, 1, -1, 0.5, 2, 3.14159265, -2.718, 88, -103, 1e-30, 1e30, 9**9**9, -9**9**9);

# subnormals of both precisions, nan, arguments too large for a naive range
# reduction, and the edges of pow's exponent
push @in,
    (
    2**-149,           -(2**-149),              2**-140,   2**-126,
    2**-1074,          2**-1060,                2**-1022,  0.75 * 2**-1022,
    9**9**9 - 9**9**9, 1e5,                     -1e5,      1e8 + 0.5,
    2**31,             -(2**31),                2**40 + 1, 1e15,
    -1e15,             6.283185307179586 * 1e6, 2**53 - 1, 0.9999999,
    1.0000001,         2**-24,                  710,       -745,
    88.7,              -87.3,                   3.5,       -3.5,
    1e-8,
    );
push @in, map { (rand(2) - 1) * (10**(rand(8) - 3)) } 1 .. 2000;
my @in2 = map { (rand(2) - 1) * 4 } @in;
$in2[$_] = int $in2[$_] for grep { $_ % 5 == 0 } 0 .. $#in2;    # integer exponents for negative bases
{
    # exponents at the edges: 0, +-1, huge, the largest odd integer, half integers, nan, inf
    my @edge = (
        0, 1, -1, 0.5, -0.5, 2, -2, 3, -3, 1024, -1024,
        2**24 + 1,
        2**53 - 1,
        1e30, 9**9**9, -9**9**9, 9**9**9 - 9**9**9,
        0.5,  1e-30
    );
    $in2[$_] = $edge[ $_ % @edge ] for 0 .. 43;    # every special base meets an edge exponent
    $in2[ $_ + 44 ] = $edge[$_] for 0 .. $#edge;
}

my sub run ($engine, $mode, $type) {
    my $r = PerCUDA->new(
        engine   => $engine,
        mode     => $mode,
        size     => 'in',
        argument => [ in => $type, in2 => $type, out => $type ],
        returns  => ['out'],
        source   => $KERNEL,
        $type eq 'd' ? (precision => 'double') : (),
    );
    return $r->run([@in], [@in2], [ map { [ (0) x 9 ] } @in ]);
}

my sub same ($p, $g) { return "$p" eq "$g" || $p == $g }

my sub ulps ($p, $g, $type) {
    return 0       if same($p, $g);
    return 9**9**9 if $p != $p || $g != $g || abs($p) == 9**9**9 || abs($g) == 9**9**9;
    my $scale = abs($p) > abs($g) ? abs($p) : abs($g);
    my $ulp   = $scale * ($type eq 'f' ? 2**-23 : 2**-52);
    my $min   = $type eq 'f' ? 2**-149 : 2**-1074;
    return abs($p - $g) / ($ulp > $min ? $ulp : $min);
}

for my $type (qw(f d)) {
    subtest "perl engine without errors ($type)" => sub {
        for my $mode (qw(fast compat exact)) {
            my $out = run('perl', $mode, $type);
            my ($zero, $minus) = (0, 3);    # rows of 0 and -1
            is "$out->[$zero][1]",  '-Inf',   "$mode: log(0) is -inf";
            is "$out->[$minus][1]", 'NaN',    "$mode: log(-1) is nan";
            is "$out->[$minus][7]", 'NaN',    "$mode: sqrt(-1) is nan";
            is $out->[5][6],        2 + 2000, "$mode: floor and ceil";
            ok abs($out->[4][0] - exp(0.125)) < 1e-6, "$mode: exp";
        }
    };

    next unless gpu_available();

    subtest "exact: gpu and perl agree bit for bit ($type)" => sub {
        my ($gpu, $perl) = (run('gpu', 'exact', $type), run('perl', 'exact', $type));
        for my $k (0 .. $#NAMES) {
            my @bad = grep { !same($perl->[$_][$k], $gpu->[$_][$k]) } 0 .. $#in;
            is scalar @bad, 0, $NAMES[$k]
                or diag join "\n",
                map { "in=$in[$_] in2=$in2[$_]: perl=$perl->[$_][$k] gpu=$gpu->[$_][$k]" } @bad[ 0 .. 2 ];
        }
    };

    subtest "compat: gpu (CUDA math) and perl differ by a few ulp at most ($type)" => sub {
        my ($gpu, $perl) = (run('gpu', 'compat', $type), run('perl', 'compat', $type));
        for my $k (0 .. $#NAMES) {
            next if $NAMES[$k] =~ /pow/;    # the error of pow grows with the result; compared below
            my ($worst) = sort { $b <=> $a } map { ulps($perl->[$_][$k], $gpu->[$_][$k], $type) } 0 .. $#in;
            cmp_ok $worst, '<=', 4, "$NAMES[$k] (worst $worst ulp)";
        }
        my @bad = grep {
            my ($p, $g) = ($perl->[$_][5], $gpu->[$_][5]);
            !same($p, $g) && !(abs($p - $g) <= 1e-5 * abs($p))
        } 0 .. $#in;
        is scalar @bad, 0, 'pow within 1e-5 relative';
    };
}

subtest 'accuracy of the exact mode functions' => sub {

    # PerCUDA::Math against Perl's double precision functions
    my $out = run('perl', 'exact', 'd');
    my %worst;
    for my $i (0 .. $#in) {
        my ($v, $w) = ($in[$i], $in2[$i]);
        my %ref = (exp => exp($v / 4), sin => sin($v), cos => cos($v), atan2 => atan2($w, $v));
        $ref{log}  = log($v)  if $v > 0;
        $ref{pow}  = $v**$w   if $v > 0 && $v != 9**9**9 && $w == $w && abs($w) != 9**9**9;
        $ref{sqrt} = sqrt($v) if $v >= 0;
        for my $k (0 .. 5, 7) {
            my $r = $ref{ $NAMES[$k] } // next;
            next if ($k == 2 || $k == 3) && abs($v) > 2e8;    # the documented range of sin and cos
            next if $k == 5 && (abs($r) < 2**-1000 || abs($r) == 9**9**9);    # pow's own over- and underflow
            next if abs($r) > 1e300 || $r != $r || abs($r) == 9**9**9;
            my $got = $out->[$i][$k];
            my $u;
            if (abs($r) < 1e-3) {

                # no relative accuracy near a zero of the function (sin(pi)):
                # the absolute error counts, in ulps of 1.0
                $u = abs($got - $r) / 2**-52;
            }
            else {
                $u = ulps($got, $r, 'd');
            }
            $worst{ $NAMES[$k] } = $u if $u > ($worst{ $NAMES[$k] } // 0);
        }
    }
    for my $name (sort keys %worst) {
        my $limit = $name eq 'pow' ? 32 : $name eq 'sqrt' ? 0 : 4;    # sqrt is correctly rounded
        cmp_ok $worst{$name}, '<=', $limit, "$name within $limit ulp (worst $worst{$name})";
    }
};

subtest 'sin and cos of huge arguments stay within [-1, 1]' => sub {
    require PerCUDA::Math;
    my $inf = 9**9**9;
    for my $type (qw(f d)) {
        my $sin = \&{"PerCUDA::Math::sin_$type"};
        my $cos = \&{"PerCUDA::Math::cos_$type"};
        my @bad;
        for my $v (1e5, 1e8, 2**31, 2**40 + 1, 1e15, 1e30, 2**100, 3e38, -1e30) {
            for my $f ($sin, $cos) {
                my $r = $f->($v);
                push @bad, "$v: $r" unless $r == $r && abs($r) <= 1;
            }
        }

        # Beyond the documented range only precision may be lost; today the
        # reduction overflows (single from 2**31, double from 2**40).
        todo 'sin and cos of finite huge arguments leave [-1, 1] in exact mode' => sub {
            is scalar(@bad), 0, "$type: |sin|, |cos| <= 1 for every finite argument" or diag join "\n", @bad[ 0 .. 3 ];
        };
    }
};

subtest 'special inputs through the perl engine' => sub {
    my $nan = 9**9**9 - 9**9**9;
    for my $mode (qw(compat exact)) {
        my $out = run('perl', $mode, 'd');
        my ($i) = grep { $in[$_] != $in[$_] } 0 .. $#in;
        is [ map { "$_" } @{ $out->[$i] }[ 0 .. 5, 7 ] ], [ ('NaN') x 6, 'NaN' ], "$mode: nan in, nan out"
            unless $in2[$i] == 0;
        my ($tiny) = grep { $in[$_] == 2**-1074 } 0 .. $#in;
        is $out->[$tiny][7], sqrt(2**-1074), "$mode: sqrt of the smallest subnormal";
        is $out->[$tiny][2], 2**-1074,       "$mode: sin of a subnormal is the subnormal" if $mode eq 'exact';
    }
};

subtest 'C99 Annex F special cases of pow and atan2' => sub {
    require PerCUDA::Math;
    my $inf = 9**9**9;
    my $nz  = $PerCUDA::Math::NZERO;
    my $nan = $PerCUDA::Math::NAN;
    my sub show ($v) {
        return
              $v != $v    ? 'nan'
            : $v == $inf  ? '+inf'
            : $v == -$inf ? '-inf'
            : $v == 0     ? (PerCUDA::Math::signbit($v) ? '-0' : '+0')
            :               $v;
    }
    my @pow = (

        # x, y, expected
        [ $nz,   3,    '-0' ],   [ $nz,   -3,    '-inf' ], [ 0,     3,     '+0' ],   [ 0,     -3,    '+inf' ],
        [ $nz,   2,    '+0' ],   [ $nz,   -2,    '+inf' ], [ $nz,   0.5,   '+0' ],   [ $nz,   -0.5,  '+inf' ],
        [ $nz,   $inf, '+0' ],   [ $nz,   -$inf, '+inf' ], [ 0,     -$inf, '+inf' ], [ $nz,    1e30, '+0' ],
        [ -$inf,  3,   '-inf' ], [ -$inf,  2,    '+inf' ], [ -$inf,  0.5,  '+inf' ], [ -$inf,  2.5,  '+inf' ],
        [ -$inf, -3,   '-0' ],   [ -$inf, -2,    '+0' ],   [ -$inf, -0.5,  '+0' ],   [ -$inf, -2.5,  '+0' ],
        [ -$inf, $inf, '+inf' ], [ -$inf, -$inf, '+0' ],   [ $inf,  -2,    '+0' ],   [ $inf,   2.5,  '+inf' ],
        [ -1,    $inf, 1 ],      [ -1,    -$inf, 1 ],      [ 1,     $inf,  1 ],      [ 1,     $nan,  1 ],
        [ $nan,  0,    1 ],      [ $nz,   0,     1 ],      [ -$inf, 0,     1 ],      [ $nan,  2,     'nan' ],
        [  2,    $nan, 'nan' ],  [ -2,    0.5,   'nan' ],  [ -0.5,  $inf,  '+0' ],   [ -0.5,  -$inf, '+inf' ],
        [  2,    $inf, '+inf' ], [  2,    -$inf, '+0' ],   [  0.5,  $inf,  '+0' ],   [  0.5,  -$inf, '+inf' ],
        [ -2,    $inf, '+inf' ], [ -2,    -3,    -0.125 ], [ -2,    3,     -8 ],
    );
    for my $type (qw(f d)) {
        my $fn = \&{"PerCUDA::Math::pow_$type"};
        for my $c (@pow) {
            my ($x, $y, $want) = @$c;
            is show($fn->($x, $y)), $want, "pow_$type(" . show($x) . ', ' . show($y) . ") is $want";
        }
        my $at    = \&{"PerCUDA::Math::atan2_$type"};
        my $pi    = atan2(0, -1);
        my @atan2 = (

            # y, x, expected
            [ $nz, 1,   '-0' ], [ $nz, 0,   '-0' ], [ $nz, $inf, '-0' ], [ 0,  1, '+0' ], [ 0,   0,     '+0' ],
            [ 0,   $nz, $pi ],  [ $nz, $nz, -$pi ], [ $nz, -1,   -$pi ], [ 0, -1, $pi ],  [ $nz, -$inf, -$pi ],
        );
        for my $c (@atan2) {
            my ($y, $x, $want) = @$c;
            my $raw = $at->($y, $x);
            my $got = show($raw);
            if ($want =~ /\A[-+](?:0|inf)\z/) {
                is $got, $want, "atan2_$type(" . show($y) . ', ' . show($x) . ") is $want";
            }
            else {
                cmp_ok abs($raw - $want), '<', 1e-6,
                    "atan2_$type(" . show($y) . ', ' . show($x) . ') is ' . sprintf('%.4f', $want);
            }
        }
    }
};

subtest 'random() converts a float argument as the GPU does in every mode' => sub {
    my @v = (1e10, -1e10, 3e9, 2147483647.0, 1e30, 9**9**9, -9**9**9, 5.7);
    my %out;
    for my $mode (qw(fast compat)) {
        my $r = PerCUDA->new(
            engine   => 'perl',
            mode     => $mode,
            size     => 'a',
            argument => [ a => 'f', o => 'f' ],
            returns  => ['o'],
            source   => 'my $i = thread_index(); $o->[$i] = random(7, $a->[$i]);',
        );
        $out{$mode} = $r->run([@v], [ (0) x @v ]);
    }
    is $out{fast}, $out{compat}, 'saturating conversion in fast mode too';
};

like dies { PerCUDA->new(mode => 'slow', argument => [ a => 'f' ], source => 'my $x = thread_index(); $a->[$x] = 1;') },
    qr/mode must be/,
    'rejects unknown modes';

done_testing;

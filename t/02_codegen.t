use v5.40;
use Test2::V0;
use PerCUDA;

my $runner = PerCUDA->new(
    engine   => 'perl',
    argument => [ a => 'f', out => 'i', n => 'i' ],
    returns  => ['out'],
    source   => <<'K',
my ($x, $y) = thread_index();
my $i = 0;
my $f = 0;
$f = $f + $a->[$x][$y] / 2;
my $q = 7 / 2;
$i = $i + $n;
for (my $k = 0; $k < $n - 1; $k++) { $i += $k; }
for (my $j = 0; $j < $n; $j++) { $j++; }
$out->[$x][$y] = $i + $f + $q;
K
);

subtest 'CUDA' => sub {
    my $c = $runner->cuda_source;
    like $c,
        qr/extern "C" __global__ void percuda_kernel\(const float \*__restrict__ v_a, int \*__restrict__ v_out, int v_n, int percuda_size_x, int percuda_size_y, int percuda_offset_x, int d_a_1, int d_out_1\)/,
        'signature: read-only arrays are const, scalars and sizes by value';
    like $c, qr/\bint l\d+_i = 0;/,                              'int local stays int';
    like $c, qr/\bfloat l\d+_f = /,                              'local assigned a float becomes float';
    like $c, qr/\bfloat l\d+_q = /,                              'division yields float';
    like $c, qr/v_a\[\(percuda_x\) \* d_a_1 \+ \(percuda_y\)\]/, 'row-major flattening';
    like $c, qr/int percuda_x = \(blockIdx\.y \+ percuda_offset_x\) \* blockDim\.y \+ threadIdx\.y;/,
        'first axis runs along CUDA y, shifted by the block offset';
    like $c, qr/int percuda_y = blockIdx\.x \* blockDim\.x \+ threadIdx\.x;/, 'last axis runs along CUDA x (coalesced)';
    like $c, qr/if \(percuda_x >= percuda_size_x \|\| percuda_y >= percuda_size_y\) return;/, 'bounds guard';
};

subtest 'Perl' => sub {
    my $perl = $runner->perl_source;
    like $perl, qr/for my \$l\d+_k \(0 \.\. .*\$v_n - 1.* - 1\) \{/, 'counting loop becomes a range';
    like $perl, qr/for \(; \(\$l\d+_j < \$v_n\); /,                  'loop that assigns its counter stays C style';
};

subtest 'Perl: work moved out of the inner loops' => sub {
    my sub perl_source (%opt) {
        return PerCUDA->new(
            engine   => 'perl',
            argument => [ a => 'i', out => 'i' ],
            returns  => ['out'],
            %opt,
        )->perl_source;
    }
    my $perl = perl_source(source => <<'K');
my ($x, $y, $z) = thread_index();
my ($nx, $ny, $nz) = grid_size();
my $s = 0;
for my $k (-1 .. 1) { $s += $a->[$x][$y][($z + $k + $nz) % $nz]; }
$out->[$x][$y][$z] = $s + $a->[$x][$z][$y];
K
    like $perl, qr/my \$percuda_r1_a = \$v_a->\[\$percuda_x\] \/\/ \[\];/,          'read-only row looked up per x';
    like $perl, qr/my \$percuda_r2_a = \$percuda_r1_a->\[\$percuda_y\] \/\/ \[\];/, 'and per y';
    like $perl, qr/my \$percuda_r2_out = defined \$percuda_r1_out \? \$percuda_r1_out->\[\$percuda_y\] : undef;/,
        'rows of a written array are looked up without creating them';
    like $perl,
        qr/\(\$percuda_r2_out \/\/= \(\$percuda_r1_out \/\/= \$v_out->\[\$percuda_x\] \/\/= \[\]\)->\[\$percuda_y\] \/\/= \[\]\)->\[\$percuda_z\] = /,
        'store through the row, created by the first access that runs';

    # A thread that never touches a written array does not grow it.
    my $guarded = PerCUDA->new(
        engine   => 'perl',
        argument => [ out => 'i', n => 'i' ],
        returns  => ['out'],
        size     => [ 6, 2 ],
        source   => 'my ($x, $y) = thread_index(); $out->[$x][$y] = $x + $y if $x < $n;',
    );
    is scalar $guarded->run([ [ 9, 9 ], [ 9, 9 ], [ 9, 9 ] ], 3), [ [ 0, 1 ], [ 1, 2 ], [ 2, 3 ] ],
        'rows beyond a bounds check are not created';
    like $perl,   qr/\$percuda_r1_a->\[\$percuda_z\]->\[/, 'only the leading thread indices are hoisted';
    unlike $perl, qr/\$v_a->\[\$percuda_x\]->/,            'no lookup of the row at each access';
    like $perl,   qr/\(-1\) \.\. 1/,                       'negative int literal needs no wrapping';
    like $perl,   qr/% \$percuda_size_z\)/,                'modulus by a grid size needs no zero test';
    unlike $perl, qr/\$percuda_size_z \?/,                 'and no zero test';
    is scalar(() = $perl =~ /4294967296/g), 3, 'one wrap per int sum chain (the index, $s and the store)';

    unlike perl_source(check => 1, source => 'my ($x, $y) = thread_index(); $out->[$x][$y] = $a->[$x][$y];'),
        qr/percuda_r1/, 'nothing is hoisted with check';
    my $moved = perl_source(source => 'my ($x, $y) = thread_index(); $x = $x - 0; $out->[$x][$y] = $a->[$x][$y];');
    unlike $moved, qr/percuda_r1/, 'nor when the kernel assigns the thread index';
    unlike perl_source(source => 'my ($x, $y) = thread_index(); my ($n, $m) = grid_size(); $n = 0;'
            . ' $out->[$x][$y] = $a->[$x][$y] % $n;'), qr/% \$percuda_size_x\)/,
        'an assigned grid size keeps the zero test';

    my $wrap = PerCUDA->new(
        engine   => 'perl',
        argument => [ in => 'i', out => 'i' ],
        returns  => ['out'],
        source   => 'my $x = thread_index(); my $v = $in->[$x];'
            . ' $out->[$x] = $v + $v + $v - $x + 2147483647 - -2147483648 + ($v - 5) % 3;',
    );
    my sub i32 ($v) { return (($v + 2**31) % 2**32) - 2**31 }
    my @in = (0, 1, -1, 2**31 - 1, -2**31, 1234567890, -987654321);
    is $wrap->run([@in], []), [
        map {
            my $v = $in[$_];
            i32(i32(3 * $v - $_ + 2**32 - 1) + i32($v - 5) % 3)
        } 0 .. $#in
        ],
        'a chain of int sums wraps like 32-bit integers';
};

subtest 'write analysis' => sub {
    my sub analyze ($source) {
        my $ast = PerCUDA::Parser->new(source => 'my ($x, $y) = thread_index(); ' . $source)->parse;

        # the analyzer takes the dimension count that the kernel declares
        return PerCUDA::Analyzer->new(
            ast => $ast,
            'dim', PerCUDA::Analyzer::index_dim($ast), arguments => [ [ a => 'f' ], [ out => 'f' ] ]
        );
    }
    my sub covered ($source) { return analyze($source)->args->[1]{covered} }

    ok covered('my $v = $a->[$x][$y]; $out->[$x][$y] = $v;'), 'unconditional store into the own element';
    ok !covered('$out->[$y][$x] = 1;'),                       'transposed store';
    ok !covered('return if $x; $out->[$x][$y] = 1;'),         'store after a return';
    ok !covered('$out->[$x][$y] = 1 if $y;'),                 'conditional store';
    ok !covered('$out->[$x][$y] = $out->[$x][$y] + 1;'),      'array is read';
    ok !covered('$x = 0; $out->[$x][$y] = 1;'),               'thread index reassigned';

    ok analyze('$out->[$x][0] = 1; $out->[$x][$y] += 2;')->writes_own_rows, 'all stores use $x first';
    ok !analyze('$out->[$y][$x] = 1;')->writes_own_rows,                    'store into another row';
    ok !analyze('$out->[$x][$y] = $out->[$x-1][$y] + 1;')->writes_own_rows, 'read of a row another thread writes';
    ok !analyze('$out->[$x][$y] = $a->[$x][$y]; $a->[$x][$y] = $out->[$y][$x];')->writes_own_rows,
        'read of another row of a written array';
    ok analyze('$out->[$x][$y] = $a->[$x-1][$y] + $out->[$x][$y-1];')->writes_own_rows,
        'reads of other rows of arrays never written';
};

done_testing;

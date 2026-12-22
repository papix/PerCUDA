use v5.40;
use Test2::V0;
use File::Path ();
use File::Temp ();
use PerCUDA;

my sub runner ($source, %args) {
    return PerCUDA->new(
        engine   => 'perl',
        argument => [ in => 'i', out => 'f' ],
        returns  => ['out'],
        source   => $source,
        %args,
    );
}

my $in = [
    map {
        my $i = $_;
        [ map { $i * 7 - $_ * 3 } 0 .. 8 ]
    } 0 .. 12
];    # 13 x 9
my $kernel =
    'my ($x, $y) = thread_index(); my $s = 0.0; for my $k (0 .. $in->[$x][$y] % 5) { $s += $k / 3; } $out->[$x][$y] = $s;';
my $expected = runner($kernel)->run($in, []);

for my $jobs (2, 4, 13, 50, 'max') {
    is scalar runner($kernel, perl_processes => $jobs)->run($in, []), $expected,
        "perl_processes => $jobs gives the same result";
}

# Stores into rows of other threads cannot be split; the kernel runs in one process.
my $other_rows = 'my ($x, $y) = thread_index(); $out->[12 - $x][$y] = $in->[$x][$y];';
is scalar runner($other_rows, perl_processes => 4)->run($in, []), runner($other_rows)->run($in, []),
    'kernels writing other rows fall back to one process';

my $out = [ map { [ (5) x 9 ] } 0 .. 12 ];
runner('my ($x, $y) = thread_index(); $out->[$x][$y] = 1 if $y == 0;', perl_processes => 3)->run($in, $out);
is [ map { "@$_" } @$out ], [ ("1 5 5 5 5 5 5 5 5") x 13 ], 'unwritten elements keep their values';

# Rows come back packed for int arrays and float arrays (except in fast
# mode), and through Storable otherwise; rank 1 and 3 outputs too.
for my $case (
    [ 'int, rank 1',   [ out => 'i' ], 'my $x = thread_index(); $out->[$x] = $x * 3 - 7;' ],
    [ 'float, rank 3', [ out => 'f' ], 'my ($x, $y, $z) = thread_index(); $out->[$x][$y][$z] = $x / 3 + $y - $z;' ],
    [ 'double',        [ out => 'd' ], 'my ($x, $y) = thread_index(); $out->[$x][$y] = $x / 7 + $y;' ],
    [ 'float in fast mode',   [ out => 'f' ], 'my ($x, $y) = thread_index(); $out->[$x][$y] = $x / 7 + $y;', 'fast' ],
    [ 'conditional int rows', [ out => 'i' ], 'my ($x, $y) = thread_index(); $out->[$x][$y] = $x if $y % 2;' ],
    [
        'int holding inf and floats beyond 64 bits',
        [ out => 'i' ],
        'my ($x, $y) = thread_index(); $out->[$x][$y] = $x == 0 ? 1.0 / 0.0 : $x == 1 ? 1e20 : $y;'
    ],
    )
{
    my ($name, $argument, $source, $mode) = @$case;
    my sub run_with ($processes) {
        my $out = $source =~ /\$z/
            ? [
            map {
                [ map { [ (5) x 3 ] } 1 .. 4 ]
            } 1 .. 9
            ]
            : $source =~ /\$y/ ? [ map { [ (5) x 6 ] } 1 .. 9 ]
            :                    [ (5) x 9 ];
        return PerCUDA->new(
            engine         => 'perl',
            argument       => $argument,
            returns        => ['out'],
            source         => $source,
            perl_processes => $processes,
            mode           => $mode // 'compat',
        )->run($out);
    }
    is scalar run_with(4), run_with(1), "$name: same result in 4 processes";
}

# An output every thread overwrites is not converted: its old contents do
# not matter.
is
    scalar runner('my ($x, $y) = thread_index(); $out->[$x][$y] = $in->[$x][$y] / 2;')
    ->run($in, [ map { [ ('junk', undef, 1e300) x 3 ] } 0 .. 12 ]), [
    map {
        [ map { $_ / 2 } @$_ ]
    } @$in
    ],
    'an overwritten output ignores what it held';

# A worker that dies outside the kernel (here while sending its rows, and
# again while sending the error) still leaves through _exit: it must not go
# on running this test as a second process.
{
    no warnings 'redefine';
    local *Storable::freeze = sub { die "cannot freeze\n" };
    like dies { runner($kernel, perl_processes => 2)->run($in, []) }, qr/a worker process exited unexpectedly/,
        'a worker failing outside the kernel is reported';
}

subtest 'number of CPUs' => sub {
    my sub cpus (%files) {
        my $root = File::Temp->newdir;
        for my $path (keys %files) {
            my $dir = "$root$path" =~ s{/[^/]*\z}{}r;
            File::Path::make_path($dir);
            open my $fh, '>', "$root$path" or die $!;
            print {$fh} $files{$path};
            close $fh;
        }
        return PerCUDA::_cpu_count("$root");
    }
    my $cpuinfo = join '', map { "processor\t: $_\n" } 0 .. 5;
    is cpus(), '1', 'nothing known: 1';
    is cpus('/proc/cpuinfo' => $cpuinfo), 6, 'every CPU';
    is cpus('/proc/cpuinfo' => $cpuinfo, '/proc/self/status' => "Name:\tperl\nCpus_allowed_list:\t0-3,8,10-11\n"), 7,
        'the CPUs the process may run on';
    my %v2 = (
        '/proc/cpuinfo'              => $cpuinfo,
        '/proc/self/cgroup'          => "0::/a/b\n",
        '/sys/fs/cgroup/a/b/cpu.max' => "max 100000\n",
        '/sys/fs/cgroup/a/cpu.max'   => "250000 100000\n",
    );
    is cpus(%v2),                                                   3, 'cgroup v2 quota of an ancestor, rounded up';
    is cpus(%v2, '/sys/fs/cgroup/a/b/cpu.max' => "50000 100000\n"), 1, 'at least 1';
    is cpus(
        '/proc/cpuinfo'                                         => $cpuinfo,
        '/proc/self/cgroup'                                     => "5:memory:/x\n4:cpu,cpuacct:/docker/x\n",
        '/sys/fs/cgroup/cpu,cpuacct/docker/x/cpu.cfs_quota_us'  => "-1\n",
        '/sys/fs/cgroup/cpu,cpuacct/docker/x/cpu.cfs_period_us' => "100000\n",
        '/sys/fs/cgroup/cpu/cpu.cfs_quota_us'                   => "200000\n",
        '/sys/fs/cgroup/cpu/cpu.cfs_period_us'                  => "100000\n",
        ),
        2, 'cgroup v1 quota';
};

like dies { runner($kernel, perl_processes => 0) },      qr/perl_processes must be/, 'rejects 0';
like dies { runner($kernel, perl_processes => 'many') }, qr/perl_processes must be/, 'rejects words';

# -0.0 and nan survive the trip back from the workers, for every type, mode and rank.
{
    my $nz    = unpack 'd', pack 'Q', 1 << 63;
    my $nan   = -sin(9**9**9);
    my $bits  = sub ($v) { unpack 'Q', pack 'd', $v };
    my $cases = [
        [ 'double', 1, 'compat', [ $nz, 1.5, $nz, $nan ] ],
        [ 'float',  1, 'fast',   [ $nz, 1.5, $nz, $nan ] ],
        [ 'float',  1, 'compat', [ $nz, 1.5, $nz, $nan ] ],
        [ 'double', 2, 'compat', [ map { [ $nz, 2.5 ] } 1 .. 4 ] ],
        [
            'double', 3, 'compat',
            [
                map {
                    [ map { [ $nz, 0.5 ] } 1 .. 2 ]
                } 1 .. 4
            ]
        ],
        [
            'int',
            3,
            'compat',
            [
                map {
                    [ map { [ 3, -4 ] } 1 .. 2 ]
                } 1 .. 4
            ]
        ],
    ];
    for my $case (@$cases) {
        my ($type, $rank, $mode, $data) = @$case;
        my $source = 'my $i = thread_index(); $o->[$i] = $x->[$i];';
        my $t      = substr $type, 0, 1;
        my @names  = qw(i j k);
        if ($rank > 1) {
            my $index = join '', map { "[\$$_]" } @names[ 0 .. $rank - 1 ];
            $source = 'my ('
                . join(', ', map { "\$$_" } @names[ 0 .. $rank - 1 ])
                . ') = thread_index(); $o->'
                . $index
                . ' = $x->'
                . $index . ';';
        }
        my $pc = PerCUDA->new(
            engine         => 'perl',
            mode           => $mode,
            argument       => [ x => $t, o => $t ],
            source         => $source,
            returns        => ['o'],
            perl_processes => 3,
        );
        my $got = $pc->run($data, []);

        my $flatten;
        $flatten = sub ($v) {
            ref $v ? map { $flatten->($_) } @$v : $v;
        };
        is [ map { $bits->($_) } map { $flatten->($_) } $got ], [ map { $bits->($_) } map { $flatten->($_) } $data ],
            "$type rank $rank in mode $mode keeps -0.0 and nan with perl_processes";
    }
}
done_testing;
